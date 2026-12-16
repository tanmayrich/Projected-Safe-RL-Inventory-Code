from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from torch.distributions import Normal
from torch.optim import Adam

from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.utils import set_seed, ensure_dir


# ============================================================
# SAC CONSTANTS
# ============================================================

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


# ============================================================
# CONFIGURATION
# ============================================================

def load_cfg(path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return yaml.safe_load(f)


# ============================================================
# OBSERVATION PREPARATION
# ============================================================

def obs_vector(obs):
    """
    Uses the same global information available to the PPO actor.

    flat:
        normalized inventory-system state

    customer_demand_hist:
        recent demand history for non-stationary demand
    """

    return np.concatenate([

        np.asarray(
            obs["flat"],
            dtype=np.float32,
        ),

        np.asarray(
            obs["customer_demand_hist"],
            dtype=np.float32,
        ),

    ]).astype(np.float32)


# ============================================================
# SAC ACTOR
# ============================================================

class SACActor(nn.Module):

    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden,
        max_order,
    ):

        super().__init__()

        self.action_dim = int(
            action_dim
        )

        self.max_order = float(
            max_order
        )

        self.net = nn.Sequential(

            nn.Linear(
                obs_dim,
                hidden,
            ),

            nn.ReLU(),

            nn.Linear(
                hidden,
                hidden,
            ),

            nn.ReLU(),

        )

        self.mean = nn.Linear(
            hidden,
            action_dim,
        )

        self.log_std = nn.Linear(
            hidden,
            action_dim,
        )


    def forward(
        self,
        obs,
    ):

        h = self.net(
            obs
        )

        mean = self.mean(
            h
        )

        log_std = torch.clamp(

            self.log_std(
                h
            ),

            LOG_STD_MIN,
            LOG_STD_MAX,

        )

        return (
            mean,
            log_std,
        )


    def sample(
        self,
        obs,
    ):
        """
        Reparameterized SAC action.

        Network:
            z ~ Normal(mu, sigma)

            y = tanh(z)

        y is mapped from [-1, 1] to [0, max_order].

        Important:
        The entropy log-probability is kept in the normalized
        squashed-action space. This avoids introducing the large
        constant log(max_order/2) into automatic alpha tuning.
        """

        mean, log_std = self(
            obs
        )

        std = torch.exp(
            log_std
        )

        dist = Normal(
            mean,
            std,
        )

        z = dist.rsample()

        squashed = torch.tanh(
            z
        )

        # ----------------------------------------------
        # Convert [-1,1] -> [0,1]
        # ----------------------------------------------

        unit_action = (
            squashed
            + 1.0
        ) / 2.0

        # ----------------------------------------------
        # Physical inventory action
        # ----------------------------------------------

        action = (
            unit_action
            * self.max_order
        )

        # ----------------------------------------------
        # SAC log probability
        #
        # tanh correction is required.
        #
        # We deliberately do NOT subtract the constant
        # affine scaling term max_order/2 here.
        # This keeps target_entropy = -action_dim
        # meaningful for automatic entropy tuning.
        # ----------------------------------------------

        log_prob = (

            dist.log_prob(
                z
            )

            - torch.log(

                1.0
                - squashed.pow(2)
                + 1e-6

            )

        ).sum(
            dim=-1,
            keepdim=True,
        )

        return (
            action,
            log_prob,
        )


    def deterministic(
        self,
        obs,
    ):
        """
        Deterministic action for final evaluation.
        """

        mean, _ = self(
            obs
        )

        squashed = torch.tanh(
            mean
        )

        action = (

            (
                squashed
                + 1.0
            )

            / 2.0

            * self.max_order

        )

        return action


# ============================================================
# Q NETWORK
# ============================================================

class QNetwork(nn.Module):

    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden,
        max_order,
    ):

        super().__init__()

        self.max_order = float(
            max_order
        )

        self.net = nn.Sequential(

            nn.Linear(
                obs_dim
                + action_dim,
                hidden,
            ),

            nn.ReLU(),

            nn.Linear(
                hidden,
                hidden,
            ),

            nn.ReLU(),

            nn.Linear(
                hidden,
                1,
            ),

        )


    def forward(
        self,
        obs,
        action,
    ):

        # Normalize physical actions to approximately [0,1]
        action_scaled = (
            action
            / self.max_order
        )

        x = torch.cat(

            [
                obs,
                action_scaled,
            ],

            dim=-1,

        )

        return self.net(
            x
        )


# ============================================================
# REPLAY BUFFER
# ============================================================

class ReplayBuffer:

    def __init__(
        self,
        obs_dim,
        action_dim,
        capacity,
    ):

        self.capacity = int(
            capacity
        )

        self.obs = np.zeros(

            (
                self.capacity,
                obs_dim,
            ),

            dtype=np.float32,

        )

        self.next_obs = np.zeros_like(
            self.obs
        )

        self.action = np.zeros(

            (
                self.capacity,
                action_dim,
            ),

            dtype=np.float32,

        )

        self.reward = np.zeros(

            (
                self.capacity,
                1,
            ),

            dtype=np.float32,

        )

        self.done = np.zeros(

            (
                self.capacity,
                1,
            ),

            dtype=np.float32,

        )

        self.ptr = 0
        self.size = 0


    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
    ):

        i = self.ptr

        self.obs[i] = obs

        self.action[i] = action

        self.reward[i, 0] = float(
            reward
        )

        self.next_obs[i] = next_obs

        self.done[i, 0] = float(
            done
        )

        self.ptr = (

            self.ptr
            + 1

        ) % self.capacity

        self.size = min(

            self.size
            + 1,

            self.capacity,

        )


    def sample(
        self,
        batch_size,
        device,
    ):

        idx = np.random.randint(

            0,
            self.size,

            size=batch_size,

        )

        return (

            torch.tensor(
                self.obs[idx],
                dtype=torch.float32,
                device=device,
            ),

            torch.tensor(
                self.action[idx],
                dtype=torch.float32,
                device=device,
            ),

            torch.tensor(
                self.reward[idx],
                dtype=torch.float32,
                device=device,
            ),

            torch.tensor(
                self.next_obs[idx],
                dtype=torch.float32,
                device=device,
            ),

            torch.tensor(
                self.done[idx],
                dtype=torch.float32,
                device=device,
            ),

        )


# ============================================================
# TARGET NETWORK UPDATE
# ============================================================

def soft_update(
    target,
    source,
    tau,
):

    with torch.no_grad():

        for (
            target_param,
            source_param
        ) in zip(

            target.parameters(),
            source.parameters(),

        ):

            target_param.data.mul_(
                1.0 - tau
            )

            target_param.data.add_(

                tau
                * source_param.data

            )


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    # --------------------------------------------------------
    # Arguments
    # --------------------------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True,
    )

    args = parser.parse_args()


    # --------------------------------------------------------
    # Load configuration
    # --------------------------------------------------------

    cfg = load_cfg(
        args.config
    )

    seed = int(
        cfg["seed"]
    )

    set_seed(
        seed
    )


    # ========================================================
    # CRITICAL FOR FAIR COMPARISON
    #
    # SAC must NOT receive the proposed action-projection layer.
    #
    # The physical receiver-side guard remains part of the
    # inventory simulator.
    # ========================================================

    cfg["env"][
        "enable_action_projection"
    ] = False


    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = str(

        cfg["train"].get(
            "device",
            "cpu",
        )

    )

    print(
        "\nDevice:",
        device
    )


    # --------------------------------------------------------
    # Output folder
    # --------------------------------------------------------

    out_dir = ensure_dir(

        Path("outputs")
        / cfg["experiment_name"]

    )


    # --------------------------------------------------------
    # Environment
    # --------------------------------------------------------

    env = MultiEchelonInventoryEnv(

        cfg["env"],

        seed=seed,

    )


    obs, _ = env.reset(
        seed=seed
    )


    obs_dim = len(
        obs_vector(obs)
    )

    action_dim = int(
        env.N
    )


    # --------------------------------------------------------
    # SAC configuration
    # --------------------------------------------------------

    sac_cfg = cfg["sac"]


    total_steps = int(
        sac_cfg["total_steps"]
    )


    hidden = int(
        sac_cfg.get(
            "hidden",
            256,
        )
    )


    batch_size = int(
        sac_cfg.get(
            "batch_size",
            256,
        )
    )


    replay_size = int(
        sac_cfg.get(
            "replay_size",
            250000,
        )
    )


    learning_starts = int(
        sac_cfg.get(
            "learning_starts",
            5000,
        )
    )


    gamma = float(
        sac_cfg.get(
            "gamma",
            0.99,
        )
    )


    tau = float(
        sac_cfg.get(
            "tau",
            0.005,
        )
    )


    updates_per_step = int(

        sac_cfg.get(
            "updates_per_step",
            1,
        )

    )


    # ========================================================
    # NEW: TRAINING-ONLY REWARD SCALING
    #
    # Raw environment reward is NOT changed in reporting.
    #
    # Only the replay-buffer reward used for Q-learning
    # receives this scale.
    # ========================================================

    reward_scale = float(

        sac_cfg.get(
            "reward_scale",
            1e-4,
        )

    )


    # ========================================================
    # NEW: AUTOMATIC ENTROPY TUNING
    # ========================================================

    automatic_entropy_tuning = bool(

        sac_cfg.get(
            "automatic_entropy_tuning",
            True,
        )

    )


    initial_alpha = float(

        sac_cfg.get(
            "initial_alpha",
            0.10,
        )

    )


    alpha_lr = float(

        sac_cfg.get(
            "alpha_lr",
            3e-4,
        )

    )


    target_entropy = float(

        sac_cfg.get(
            "target_entropy",
            -float(action_dim),
        )

    )


    print(
        "\n======================================"
    )

    print(
        "SAC CONFIGURATION"
    )

    print(
        "======================================"
    )

    print(
        "Seed:",
        seed
    )

    print(
        "Total steps:",
        total_steps
    )

    print(
        "Observation dimension:",
        obs_dim
    )

    print(
        "Action dimension:",
        action_dim
    )

    print(
        "Maximum order:",
        env.max_order
    )

    print(
        "Action projection:",
        cfg["env"][
            "enable_action_projection"
        ]
    )

    print(
        "Reward scale:",
        reward_scale
    )

    print(
        "Automatic entropy tuning:",
        automatic_entropy_tuning
    )

    print(
        "Initial alpha:",
        initial_alpha
    )

    print(
        "Target entropy:",
        target_entropy
    )

    print(
        "======================================\n"
    )


    # ========================================================
    # NETWORKS
    # ========================================================

    actor = SACActor(

        obs_dim=obs_dim,

        action_dim=action_dim,

        hidden=hidden,

        max_order=env.max_order,

    ).to(device)


    q1 = QNetwork(

        obs_dim=obs_dim,

        action_dim=action_dim,

        hidden=hidden,

        max_order=env.max_order,

    ).to(device)


    q2 = QNetwork(

        obs_dim=obs_dim,

        action_dim=action_dim,

        hidden=hidden,

        max_order=env.max_order,

    ).to(device)


    target_q1 = QNetwork(

        obs_dim=obs_dim,

        action_dim=action_dim,

        hidden=hidden,

        max_order=env.max_order,

    ).to(device)


    target_q2 = QNetwork(

        obs_dim=obs_dim,

        action_dim=action_dim,

        hidden=hidden,

        max_order=env.max_order,

    ).to(device)


    target_q1.load_state_dict(
        q1.state_dict()
    )

    target_q2.load_state_dict(
        q2.state_dict()
    )


    target_q1.eval()
    target_q2.eval()


    # ========================================================
    # OPTIMIZERS
    # ========================================================

    actor_optimizer = Adam(

        actor.parameters(),

        lr=float(
            sac_cfg.get(
                "actor_lr",
                3e-4,
            )
        ),

    )


    q1_optimizer = Adam(

        q1.parameters(),

        lr=float(
            sac_cfg.get(
                "critic_lr",
                3e-4,
            )
        ),

    )


    q2_optimizer = Adam(

        q2.parameters(),

        lr=float(
            sac_cfg.get(
                "critic_lr",
                3e-4,
            )
        ),

    )


    # ========================================================
    # AUTOMATIC ALPHA / ENTROPY
    # ========================================================

    if automatic_entropy_tuning:

        log_alpha = torch.tensor(

            np.log(
                initial_alpha
            ),

            dtype=torch.float32,

            device=device,

            requires_grad=True,

        )


        alpha_optimizer = Adam(

            [log_alpha],

            lr=alpha_lr,

        )


    else:

        log_alpha = None
        alpha_optimizer = None


    # ========================================================
    # REPLAY BUFFER
    # ========================================================

    replay = ReplayBuffer(

        obs_dim=obs_dim,

        action_dim=action_dim,

        capacity=replay_size,

    )


    # ========================================================
    # INITIAL TRAINING STATE
    # ========================================================

    current_obs_vector = obs_vector(
        obs
    )


    episode_count = 0

    raw_episode_reward = 0.0


    episode_rows = []

    log_rows = []


    last_q1_loss = np.nan
    last_q2_loss = np.nan
    last_actor_loss = np.nan
    last_alpha_loss = np.nan


    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for step in range(
        1,
        total_steps + 1,
    ):


        # ====================================================
        # ACTION SELECTION
        # ====================================================

        if (
            step
            <= learning_starts
        ):

            # Random warm-up exploration
            action = np.random.uniform(

                low=0.0,

                high=env.max_order,

                size=action_dim,

            ).astype(
                np.float32
            )


        else:

            with torch.no_grad():

                obs_tensor = torch.tensor(

                    current_obs_vector,

                    dtype=torch.float32,

                    device=device,

                ).unsqueeze(0)


                action_tensor, _ = (
                    actor.sample(
                        obs_tensor
                    )
                )


                action = (

                    action_tensor
                    .squeeze(0)
                    .cpu()
                    .numpy()

                )


        # ====================================================
        # ENVIRONMENT STEP
        # ====================================================

        next_obs, raw_reward, done, info = (

            env.step(
                action
            )

        )


        next_obs_vector = obs_vector(
            next_obs
        )


        # ====================================================
        # IMPORTANT:
        #
        # Scale reward ONLY for SAC numerical training.
        #
        # Raw reward continues to be used for:
        # - reporting
        # - final evaluation
        # - manuscript objective cost
        # ====================================================

        training_reward = (

            float(raw_reward)
            * reward_scale

        )


        replay.add(

            current_obs_vector,

            action,

            training_reward,

            next_obs_vector,

            done,

        )


        # Raw environmental reward for reporting
        raw_episode_reward += float(
            raw_reward
        )


        current_obs_vector = (
            next_obs_vector
        )

        obs = next_obs


        # ====================================================
        # SAC UPDATES
        # ====================================================

        if replay.size >= max(

            batch_size,

            learning_starts,

        ):

            for _ in range(
                updates_per_step
            ):


                (
                    b_obs,
                    b_action,
                    b_reward,
                    b_next_obs,
                    b_done,
                ) = replay.sample(

                    batch_size,
                    device,

                )


                # ============================================
                # CURRENT ENTROPY COEFFICIENT
                # ============================================

                if automatic_entropy_tuning:

                    alpha = (
                        log_alpha
                        .exp()
                        .detach()
                    )

                else:

                    alpha = torch.tensor(

                        initial_alpha,

                        dtype=torch.float32,

                        device=device,

                    )


                # ============================================
                # Q TARGET
                # ============================================

                with torch.no_grad():

                    (
                        next_action,
                        next_log_prob,
                    ) = actor.sample(
                        b_next_obs
                    )


                    target_q_min = torch.minimum(

                        target_q1(

                            b_next_obs,
                            next_action,

                        ),

                        target_q2(

                            b_next_obs,
                            next_action,

                        ),

                    )


                    target_value = (

                        target_q_min

                        - alpha
                        * next_log_prob

                    )


                    q_target = (

                        b_reward

                        + gamma

                        * (
                            1.0
                            - b_done
                        )

                        * target_value

                    )


                # ============================================
                # Q1 UPDATE
                # ============================================

                current_q1 = q1(

                    b_obs,
                    b_action,

                )


                q1_loss = F.mse_loss(

                    current_q1,

                    q_target,

                )


                q1_optimizer.zero_grad()

                q1_loss.backward()

                q1_optimizer.step()


                # ============================================
                # Q2 UPDATE
                # ============================================

                current_q2 = q2(

                    b_obs,
                    b_action,

                )


                q2_loss = F.mse_loss(

                    current_q2,

                    q_target,

                )


                q2_optimizer.zero_grad()

                q2_loss.backward()

                q2_optimizer.step()


                # ============================================
                # ACTOR UPDATE
                # ============================================

                (
                    new_action,
                    log_prob,
                ) = actor.sample(
                    b_obs
                )


                q_new_action = torch.minimum(

                    q1(
                        b_obs,
                        new_action,
                    ),

                    q2(
                        b_obs,
                        new_action,
                    ),

                )


                actor_loss = (

                    alpha
                    * log_prob

                    - q_new_action

                ).mean()


                actor_optimizer.zero_grad()

                actor_loss.backward()

                actor_optimizer.step()


                # ============================================
                # AUTOMATIC ENTROPY UPDATE
                # ============================================

                if automatic_entropy_tuning:

                    alpha_loss = -(

                        log_alpha

                        * (

                            log_prob

                            + target_entropy

                        ).detach()

                    ).mean()


                    alpha_optimizer.zero_grad()

                    alpha_loss.backward()

                    alpha_optimizer.step()


                    last_alpha_loss = float(
                        alpha_loss.item()
                    )


                else:

                    last_alpha_loss = np.nan


                # ============================================
                # TARGET NETWORK UPDATE
                # ============================================

                soft_update(

                    target_q1,
                    q1,
                    tau,

                )


                soft_update(

                    target_q2,
                    q2,
                    tau,

                )


                last_q1_loss = float(
                    q1_loss.item()
                )

                last_q2_loss = float(
                    q2_loss.item()
                )

                last_actor_loss = float(
                    actor_loss.item()
                )


        # ====================================================
        # END OF EPISODE
        # ====================================================

        if done:

            episode_count += 1


            summary = info.get(
                "episode_summary",
                {}
            )


            # ----------------------------------------------
            # Robust extraction of episode diagnostics
            # ----------------------------------------------

            episode_reward_value = float(

                summary.get(

                    "episode_reward",

                    info.get(

                        "episode_reward",

                        raw_episode_reward,

                    )

                )

            )


            fill_rate = float(

                summary.get(

                    "fill_rate",

                    info.get(

                        "episode_fill_rate",

                        np.nan,

                    )

                )

            )


            same_period_fill_rate = float(

                summary.get(

                    "same_period_fill_rate",

                    info.get(

                        "episode_same_period_fill_rate",

                        np.nan,

                    )

                )

            )


            rejected_units = float(

                summary.get(

                    "arrival_rejected_units",

                    0.0,

                )

            )


            attempted_capacity_violations = float(

                summary.get(

                    "attempted_capacity_violations",

                    0.0,

                )

            )


            episode_rows.append({

                "episode":
                    episode_count,

                "environment_step":
                    step,

                # ------------------------------------------
                # RAW economics, NOT scaled
                # ------------------------------------------

                "episode_reward":
                    episode_reward_value,

                "fill_rate":
                    fill_rate,

                "same_period_fill_rate":
                    same_period_fill_rate,

                "arrival_rejected_units":
                    rejected_units,

                "attempted_capacity_violations":
                    attempted_capacity_violations,

                "service_penalty":
                    float(
                        env.service_penalty
                    ),

            })


            # ================================================
            # Keep the same adaptive service-penalty mechanism
            # used by the existing experiment.
            # ================================================

            if np.isfinite(
                fill_rate
            ):

                env.update_service_penalty(
                    fill_rate
                )


            # ================================================
            # RESET ENVIRONMENT
            # ================================================

            obs, _ = env.reset(

                seed=(
                    seed
                    + episode_count
                )

            )


            current_obs_vector = obs_vector(
                obs
            )


            raw_episode_reward = 0.0


        # ====================================================
        # PERIODIC LOGGING
        # ====================================================

        if (

            step % 5000 == 0

            or step == total_steps

        ):

            recent = (
                episode_rows[-20:]
            )


            if recent:

                reward20 = float(
                    np.mean(
                        [
                            x[
                                "episode_reward"
                            ]
                            for x
                            in recent
                        ]
                    )
                )


                fill20 = float(
                    np.mean(
                        [
                            x[
                                "fill_rate"
                            ]
                            for x
                            in recent
                        ]
                    )
                )


                immediate20 = float(
                    np.mean(
                        [
                            x[
                                "same_period_fill_rate"
                            ]
                            for x
                            in recent
                        ]
                    )
                )


                rejected20 = float(
                    np.mean(
                        [
                            x[
                                "arrival_rejected_units"
                            ]
                            for x
                            in recent
                        ]
                    )
                )


            else:

                reward20 = np.nan
                fill20 = np.nan
                immediate20 = np.nan
                rejected20 = np.nan


            # ================================================
            # CURRENT ALPHA
            # ================================================

            if automatic_entropy_tuning:

                current_alpha = float(

                    log_alpha
                    .exp()
                    .detach()
                    .cpu()
                    .item()

                )

            else:

                current_alpha = float(
                    initial_alpha
                )


            log_rows.append({

                "step":
                    step,

                "episodes_completed":
                    episode_count,

                # ------------------------------------------
                # All reported rewards remain RAW
                # ------------------------------------------

                "mean_reward_last20":
                    reward20,

                "mean_fill_last20":
                    fill20,

                "mean_same_period_fill_last20":
                    immediate20,

                "mean_rejected_units_last20":
                    rejected20,

                "service_penalty":
                    float(
                        env.service_penalty
                    ),

                # ------------------------------------------
                # SAC numerical diagnostics
                # ------------------------------------------

                "alpha":
                    current_alpha,

                "reward_scale":
                    reward_scale,

                "q1_loss":
                    last_q1_loss,

                "q2_loss":
                    last_q2_loss,

                "actor_loss":
                    last_actor_loss,

                "alpha_loss":
                    last_alpha_loss,

                "replay_size":
                    replay.size,

            })


            # ================================================
            # SAVE CSV LOGS
            # ================================================

            pd.DataFrame(
                log_rows
            ).to_csv(

                Path(out_dir)
                / "training_metrics.csv",

                index=False,

            )


            pd.DataFrame(
                episode_rows
            ).to_csv(

                Path(out_dir)
                / "episode_metrics.csv",

                index=False,

            )


            print(

                f"step={step:06d}"
                f"/{total_steps}"

                f" | episodes="
                f"{episode_count}"

                f" | reward20="
                f"{reward20:.2f}"

                f" | fill20="
                f"{fill20:.3f}"

                f" | immediate20="
                f"{immediate20:.3f}"

                f" | rejected20="
                f"{rejected20:.2f}"

                f" | alpha="
                f"{current_alpha:.5f}"

                f" | penalty="
                f"{env.service_penalty:.3f}"

            )


    # ========================================================
    # FINAL MODEL
    # ========================================================

    final_path = (

        Path(out_dir)
        / "final_model.pt"

    )


    if automatic_entropy_tuning:

        final_alpha = float(

            log_alpha
            .exp()
            .detach()
            .cpu()
            .item()

        )

    else:

        final_alpha = float(
            initial_alpha
        )


    checkpoint = {

        "algorithm":
            "sac",

        "actor_state_dict":
            actor.state_dict(),

        "q1_state_dict":
            q1.state_dict(),

        "q2_state_dict":
            q2.state_dict(),

        "target_q1_state_dict":
            target_q1.state_dict(),

        "target_q2_state_dict":
            target_q2.state_dict(),

        "actor_optimizer_state_dict":
            actor_optimizer.state_dict(),

        "q1_optimizer_state_dict":
            q1_optimizer.state_dict(),

        "q2_optimizer_state_dict":
            q2_optimizer.state_dict(),

        "config":
            cfg,

        "service_penalty":
            float(
                env.service_penalty
            ),

        "obs_dim":
            obs_dim,

        "action_dim":
            action_dim,

        "hidden":
            hidden,

        "step":
            total_steps,

        "reward_scale":
            reward_scale,

        "automatic_entropy_tuning":
            automatic_entropy_tuning,

        "target_entropy":
            target_entropy,

        "alpha":
            final_alpha,

    }


    if automatic_entropy_tuning:

        checkpoint[
            "log_alpha"
        ] = (

            log_alpha
            .detach()
            .cpu()

        )


        checkpoint[
            "alpha_optimizer_state_dict"
        ] = (

            alpha_optimizer
            .state_dict()

        )


    torch.save(

        checkpoint,

        final_path,

    )


    print(
        "\n======================================"
    )

    print(
        "SAC TRAINING COMPLETED"
    )

    print(
        "======================================"
    )

    print(
        "Final model:",
        final_path
    )

    print(
        "Episodes completed:",
        episode_count
    )

    print(
        "Final alpha:",
        final_alpha
    )

    print(
        "Reward scale:",
        reward_scale
    )

    print(
        "Action projection:",
        cfg["env"][
            "enable_action_projection"
        ]
    )

    print(
        "======================================"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()