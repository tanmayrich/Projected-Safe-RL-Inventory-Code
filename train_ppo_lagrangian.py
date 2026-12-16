from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from torch.optim import Adam

from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.models import ActorCritic, ChainGNNCritic
from inventory_rl.utils import set_seed, ensure_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tensorize_obs(obs, device):
    flat = torch.tensor(
        obs["flat"],
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    hist = torch.tensor(
        obs["customer_demand_hist"],
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    nodes = torch.tensor(
        obs["node_features"],
        dtype=torch.float32,
        device=device
    ).unsqueeze(0)

    return flat, hist, nodes


@dataclass
class Batch:
    flat: torch.Tensor
    hist: torch.Tensor
    nodes: torch.Tensor
    actions: torch.Tensor
    old_logp: torch.Tensor

    reward_adv: torch.Tensor
    reward_return: torch.Tensor

    cost_adv: torch.Tensor
    cost_return: torch.Tensor

    costs: torch.Tensor


class LagrangianBuffer:

    def __init__(self):

        self.flat = []
        self.hist = []
        self.nodes = []

        self.actions = []
        self.logp = []

        self.rewards = []
        self.costs = []

        self.dones = []

        self.values = []
        self.next_values = []

        self.cost_values = []
        self.next_cost_values = []


    def add(
        self,
        obs,
        action,
        logp,
        reward,
        cost,
        done,
        value,
        next_value,
        cost_value,
        next_cost_value,
    ):

        self.flat.append(
            np.asarray(obs["flat"], dtype=np.float32)
        )

        self.hist.append(
            np.asarray(
                obs["customer_demand_hist"],
                dtype=np.float32
            )
        )

        self.nodes.append(
            np.asarray(
                obs["node_features"],
                dtype=np.float32
            )
        )

        self.actions.append(
            np.asarray(action, dtype=np.float32)
        )

        self.logp.append(float(logp))

        self.rewards.append(float(reward))
        self.costs.append(float(cost))

        self.dones.append(float(done))

        self.values.append(float(value))
        self.next_values.append(float(next_value))

        self.cost_values.append(float(cost_value))
        self.next_cost_values.append(
            float(next_cost_value)
        )


    @staticmethod
    def gae(
        signal,
        dones,
        values,
        next_values,
        gamma,
        lam,
    ):

        signal = np.asarray(signal, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)

        values = np.asarray(values, dtype=np.float32)
        next_values = np.asarray(
            next_values,
            dtype=np.float32
        )

        advantage = np.zeros_like(signal)

        gae_value = 0.0

        for t in reversed(range(len(signal))):

            delta = (
                signal[t]
                + gamma
                * next_values[t]
                * (1.0 - dones[t])
                - values[t]
            )

            gae_value = (
                delta
                + gamma
                * lam
                * (1.0 - dones[t])
                * gae_value
            )

            advantage[t] = gae_value

        returns = advantage + values

        return advantage, returns


    def compute(
        self,
        gamma,
        gae_lambda,
        device,
    ):

        reward_adv, reward_return = self.gae(
            self.rewards,
            self.dones,
            self.values,
            self.next_values,
            gamma,
            gae_lambda,
        )

        cost_adv, cost_return = self.gae(
            self.costs,
            self.dones,
            self.cost_values,
            self.next_cost_values,
            gamma,
            gae_lambda,
        )

        reward_adv = (
            reward_adv - reward_adv.mean()
        ) / (
            reward_adv.std() + 1e-8
        )

        cost_adv = (
            cost_adv - cost_adv.mean()
        ) / (
            cost_adv.std() + 1e-8
        )

        return Batch(

            flat=torch.tensor(
                np.asarray(self.flat),
                dtype=torch.float32,
                device=device,
            ),

            hist=torch.tensor(
                np.asarray(self.hist),
                dtype=torch.float32,
                device=device,
            ),

            nodes=torch.tensor(
                np.asarray(self.nodes),
                dtype=torch.float32,
                device=device,
            ),

            actions=torch.tensor(
                np.asarray(self.actions),
                dtype=torch.float32,
                device=device,
            ),

            old_logp=torch.tensor(
                np.asarray(self.logp),
                dtype=torch.float32,
                device=device,
            ),

            reward_adv=torch.tensor(
                reward_adv,
                dtype=torch.float32,
                device=device,
            ),

            reward_return=torch.tensor(
                reward_return,
                dtype=torch.float32,
                device=device,
            ),

            cost_adv=torch.tensor(
                cost_adv,
                dtype=torch.float32,
                device=device,
            ),

            cost_return=torch.tensor(
                cost_return,
                dtype=torch.float32,
                device=device,
            ),

            costs=torch.tensor(
                np.asarray(self.costs),
                dtype=torch.float32,
                device=device,
            ),
        )


def minibatches(n, batch_size):

    ids = np.arange(n)

    np.random.shuffle(ids)

    for start in range(
        0,
        n,
        batch_size,
    ):

        yield ids[
            start:start + batch_size
        ]


def main():

    args = parse_args()

    cfg = load_cfg(args.config)

    seed = int(cfg["seed"])

    set_seed(seed)

    # Absolutely disable the proposed projection.
    cfg["env"]["enable_action_projection"] = False

    device = str(
        cfg["train"].get(
            "device",
            "cpu"
        )
    )

    out_dir = ensure_dir(
        Path("outputs")
        / cfg["experiment_name"]
    )

    env = MultiEchelonInventoryEnv(
        cfg["env"],
        seed=seed,
    )

    model = ActorCritic(

        obs_dim=env.obs_dim,

        action_dim=env.N,

        num_nodes=env.N,

        node_feat_dim=env.node_feat_dim,

        actor_hidden=int(
            cfg["model"]["actor_hidden"]
        ),

        critic_hidden=int(
            cfg["model"]["critic_hidden"]
        ),

        use_transformer=bool(
            cfg["model"].get(
                "use_transformer",
                False,
            )
        ),

        transformer_d_model=int(
            cfg["model"].get(
                "transformer_d_model",
                64,
            )
        ),

        transformer_nhead=int(
            cfg["model"].get(
                "transformer_nhead",
                4,
            )
        ),

        transformer_layers=int(
            cfg["model"].get(
                "transformer_layers",
                2,
            )
        ),

        gnn_hidden=int(
            cfg["model"].get(
                "gnn_hidden",
                64,
            )
        ),

        history_len=env.history_len,

    ).to(device)

    # Separate value estimator for constraint cost.
    cost_critic = ChainGNNCritic(

        num_nodes=env.N,

        node_feat_dim=env.node_feat_dim,

        hidden=int(
            cfg["model"].get(
                "gnn_hidden",
                64,
            )
        ),

    ).to(device)


    actor_params = (
        list(model.obs_mlp.parameters())
        + list(model.alpha_head.parameters())
        + list(model.beta_head.parameters())
    )

    if model.transformer is not None:

        actor_params += list(
            model.transformer.parameters()
        )


    actor_optimizer = Adam(

        actor_params,

        lr=float(
            cfg["train"]["actor_lr"]
        ),

    )


    reward_critic_optimizer = Adam(

        model.critic.parameters(),

        lr=float(
            cfg["train"]["critic_lr"]
        ),

    )


    lag_cfg = cfg["lagrangian"]


    cost_critic_optimizer = Adam(

        cost_critic.parameters(),

        lr=float(
            lag_cfg["cost_critic_lr"]
        ),

    )


    rollout_steps = int(
        cfg["train"]["rollout_steps"]
    )

    total_updates = int(
        cfg["train"]["total_updates"]
    )

    gamma = float(
        cfg["train"]["gamma"]
    )

    gae_lambda = float(
        cfg["train"]["gae_lambda"]
    )

    clip_ratio = float(
        cfg["train"]["clip_ratio"]
    )

    train_epochs = int(
        cfg["train"]["train_epochs"]
    )

    minibatch_size = int(
        cfg["train"]["minibatch_size"]
    )

    entropy_coef = float(
        cfg["train"]["entropy_coef"]
    )

    value_coef = float(
        cfg["train"]["value_coef"]
    )

    cost_value_coef = float(
        lag_cfg["cost_value_coef"]
    )

    max_grad_norm = float(
        cfg["train"]["max_grad_norm"]
    )

    save_every = int(
        cfg["train"].get(
            "save_every",
            20,
        )
    )


    constraint_metric = (
        lag_cfg[
            "constraint_metric"
        ]
    )

    constraint_scale = float(
        lag_cfg[
            "constraint_scale"
        ]
    )

    constraint_limit = float(
        lag_cfg[
            "constraint_limit"
        ]
    )

    dual_lr = float(
        lag_cfg["dual_lr"]
    )

    lagrange_lambda = float(
        lag_cfg["lambda_init"]
    )

    lambda_max = float(
        lag_cfg["lambda_max"]
    )


    obs, _ = env.reset(
        seed=seed
    )

    episode_count = 0

    training_rows = []


    for update in range(
        1,
        total_updates + 1,
    ):

        buffer = LagrangianBuffer()

        completed_infos = []

        constraint_costs = []


        for _ in range(
            rollout_steps
        ):

            flat_t, hist_t, node_t = (
                tensorize_obs(
                    obs,
                    device,
                )
            )


            with torch.no_grad():

                action_t, logprob_t, _ = (
                    model.act(
                        flat_t,
                        hist_t,
                        env.max_order,
                    )
                )

                value_t = model.value(
                    node_t
                )

                cost_value_t = (
                    cost_critic(
                        node_t
                    )
                )


            action_np = (
                action_t
                .squeeze(0)
                .cpu()
                .numpy()
            )


            next_obs, reward, done, info = (
                env.step(
                    action_np
                )
            )


            raw_constraint = float(
                info.get(
                    constraint_metric,
                    0.0,
                )
            )


            constraint_cost = (
                raw_constraint
                / max(
                    1e-12,
                    constraint_scale,
                )
            )


            constraint_costs.append(
                constraint_cost
            )


            with torch.no_grad():

                _, _, next_node = (
                    tensorize_obs(
                        next_obs,
                        device,
                    )
                )

                next_value = model.value(
                    next_node
                )

                next_cost_value = (
                    cost_critic(
                        next_node
                    )
                )

                if done:

                    next_value[:] = 0.0
                    next_cost_value[:] = 0.0


            buffer.add(

                obs=obs,

                action=action_np,

                logp=logprob_t.item(),

                reward=reward,

                cost=constraint_cost,

                done=done,

                value=value_t.item(),

                next_value=next_value.item(),

                cost_value=cost_value_t.item(),

                next_cost_value=(
                    next_cost_value.item()
                ),

            )


            obs = next_obs


            if done:

                episode_count += 1

                completed_infos.append(
                    info
                )

                # Keep the same service-penalty update
                # convention used by your submitted PPO.
                env.update_service_penalty(
                    info[
                        "episode_fill_rate"
                    ]
                )

                obs, _ = env.reset(
                    seed=(
                        seed
                        + episode_count
                    )
                )


        batch = buffer.compute(
            gamma=gamma,
            gae_lambda=gae_lambda,
            device=device,
        )


        n = batch.flat.shape[0]


        for _ in range(
            train_epochs
        ):

            for idx in minibatches(
                n,
                minibatch_size,
            ):

                ids = torch.tensor(
                    idx,
                    dtype=torch.long,
                    device=device,
                )


                combined_advantage = (

                    batch.reward_adv[ids]

                    - lagrange_lambda
                    * batch.cost_adv[ids]

                ) / (
                    1.0
                    + lagrange_lambda
                )


                new_logp, entropy = (
                    model.evaluate_actions(

                        batch.flat[ids],

                        batch.hist[ids],

                        batch.actions[ids],

                        env.max_order,

                    )
                )


                ratio = torch.exp(
                    new_logp
                    - batch.old_logp[ids]
                )


                surrogate1 = (
                    ratio
                    * combined_advantage
                )


                surrogate2 = (

                    torch.clamp(

                        ratio,

                        1.0
                        - clip_ratio,

                        1.0
                        + clip_ratio,

                    )

                    * combined_advantage

                )


                actor_loss = (

                    -torch.mean(

                        torch.min(
                            surrogate1,
                            surrogate2,
                        )

                    )

                    - entropy_coef
                    * entropy.mean()

                )


                reward_value = (
                    model.value(
                        batch.nodes[ids]
                    )
                )


                reward_critic_loss = (

                    value_coef

                    * torch.mean(

                        (
                            batch.reward_return[ids]
                            - reward_value
                        ) ** 2

                    )

                )


                cost_value = (
                    cost_critic(
                        batch.nodes[ids]
                    )
                )


                cost_critic_loss = (

                    cost_value_coef

                    * torch.mean(

                        (
                            batch.cost_return[ids]
                            - cost_value
                        ) ** 2

                    )

                )


                actor_optimizer.zero_grad()

                actor_loss.backward(
                    retain_graph=True
                )

                nn.utils.clip_grad_norm_(
                    actor_params,
                    max_grad_norm,
                )

                actor_optimizer.step()


                reward_critic_optimizer.zero_grad()

                reward_critic_loss.backward()

                nn.utils.clip_grad_norm_(
                    model.critic.parameters(),
                    max_grad_norm,
                )

                reward_critic_optimizer.step()


                cost_critic_optimizer.zero_grad()

                cost_critic_loss.backward()

                nn.utils.clip_grad_norm_(
                    cost_critic.parameters(),
                    max_grad_norm,
                )

                cost_critic_optimizer.step()


        mean_constraint_cost = float(

            np.mean(
                constraint_costs
            )

        )


        # Dual ascent.
        lagrange_lambda = float(

            np.clip(

                lagrange_lambda

                + dual_lr
                * (
                    mean_constraint_cost
                    - constraint_limit
                ),

                0.0,

                lambda_max,

            )

        )


        if completed_infos:

            mean_reward = float(
                np.mean(
                    [
                        x[
                            "episode_reward"
                        ]
                        for x
                        in completed_infos
                    ]
                )
            )

            mean_fill = float(
                np.mean(
                    [
                        x[
                            "episode_fill_rate"
                        ]
                        for x
                        in completed_infos
                    ]
                )
            )

            mean_same_fill = float(
                np.mean(
                    [
                        x[
                            "episode_same_period_fill_rate"
                        ]
                        for x
                        in completed_infos
                    ]
                )
            )

        else:

            mean_reward = np.nan
            mean_fill = np.nan
            mean_same_fill = np.nan


        training_rows.append({

            "update": update,

            "episodes_completed":
                episode_count,

            "mean_episode_reward":
                mean_reward,

            "mean_fill_rate":
                mean_fill,

            "mean_same_period_fill_rate":
                mean_same_fill,

            "mean_constraint_cost":
                mean_constraint_cost,

            "lagrange_lambda":
                lagrange_lambda,

            "service_penalty":
                env.service_penalty,

        })


        pd.DataFrame(
            training_rows
        ).to_csv(

            out_dir
            / "training_metrics.csv",

            index=False,

        )


        print(

            f"update={update:03d} | "

            f"reward={mean_reward:.2f} | "

            f"fill={mean_fill:.3f} | "

            f"same={mean_same_fill:.3f} | "

            f"constraint="
            f"{mean_constraint_cost:.6f} | "

            f"lambda="
            f"{lagrange_lambda:.3f}"

        )


        if (
            update
            % save_every
            == 0
        ):

            torch.save({

                "algorithm":
                    "ppo_lagrangian",

                "model_state_dict":
                    model.state_dict(),

                "cost_critic_state_dict":
                    cost_critic.state_dict(),

                "config":
                    cfg,

                "update":
                    update,

                "service_penalty":
                    env.service_penalty,

                "lagrange_lambda":
                    lagrange_lambda,

            },

            out_dir
            / f"model_update_{update}.pt"

            )


    final_path = (
        out_dir
        / "final_model.pt"
    )


    torch.save({

        "algorithm":
            "ppo_lagrangian",

        "model_state_dict":
            model.state_dict(),

        "cost_critic_state_dict":
            cost_critic.state_dict(),

        "config":
            cfg,

        "update":
            total_updates,

        "service_penalty":
            env.service_penalty,

        "lagrange_lambda":
            lagrange_lambda,

    }, final_path)


    print(
        "\nSaved final model:",
        final_path
    )


if __name__ == "__main__":
    main()