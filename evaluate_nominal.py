from __future__ import annotations

from pathlib import Path
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from scipy import stats

from inventory_rl.demand import build_demand_process
from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.models import ActorCritic
from inventory_rl.baselines import (
    OrderUpToPolicy,
    DemandSmoothingPolicy,
    SSPolicy,
)


# ============================================================
# SETTINGS
# ============================================================

SEEDS = [123, 231, 321, 777, 999]

N_EVAL_EPISODES = 50

BASE_CONFIG = "config_nominal.yaml"

OUTDIR = Path(
    "outputs/nominal_evaluation"
)

RAW_DIR = OUTDIR / "per_method_seed"

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

RAW_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# BASIC UTILITIES
# ============================================================

def load_yaml(path):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return yaml.safe_load(f)


def obs_vector(obs):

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
# Must match the training architecture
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

        h = self.net(obs)

        return (
            self.mean(h),
            self.log_std(h),
        )


    def deterministic(
        self,
        obs,
    ):

        mean, _ = self(obs)

        action = (

            (
                torch.tanh(mean)
                + 1.0
            )

            / 2.0

            * self.max_order

        )

        return action


# ============================================================
# COMMON RANDOM TRACES
# ============================================================

def generate_common_traces(
    env_cfg,
    episodes,
    base_seed=123,
):

    """
    Generates:
        - one demand value for every period
        - one lead time for every period and receiving echelon

    Thus all policies see the same exogenous scenario.
    """

    T = int(
        env_cfg["episode_length"]
    )

    N = int(
        env_cfg["num_echelons"]
    )

    lt_min = int(
        env_cfg["lead_time_min"]
    )

    lt_max = int(
        env_cfg["lead_time_max"]
    )


    traces = []


    for ep in range(
        1,
        episodes + 1,
    ):

        demand_seed = (
            base_seed
            + 10000
            + ep
        )

        lead_seed = (
            base_seed
            + 20000
            + ep
        )


        dp = build_demand_process(

            env_cfg["demand"],

            seed=demand_seed,

        )


        demand = [

            max(
                0.0,
                float(
                    np.round(
                        dp.sample()
                    )
                ),
            )

            for _ in range(T)

        ]


        rng = np.random.default_rng(
            lead_seed
        )


        lead_times = rng.integers(

            lt_min,

            lt_max + 1,

            size=(
                T,
                N,
            ),

        ).astype(int)


        traces.append({

            "episode":
                ep,

            "demand":
                demand,

            "lead_times":
                lead_times,

        })


    return traces


# ============================================================
# PPO MODEL LOADER
# ============================================================

def build_ppo_model(
    checkpoint_path,
    projection,
):

    checkpoint = torch.load(

        checkpoint_path,

        map_location="cpu",

        weights_only=False,

    )


    cfg = copy.deepcopy(
        checkpoint["config"]
    )


    cfg["env"][
        "enable_action_projection"
    ] = bool(
        projection
    )


    env = MultiEchelonInventoryEnv(

        cfg["env"],

        seed=int(
            cfg["seed"]
        ),

    )


    model = ActorCritic(

        obs_dim=env.obs_dim,

        action_dim=env.N,

        num_nodes=env.N,

        node_feat_dim=env.node_feat_dim,

        actor_hidden=int(
            cfg["model"][
                "actor_hidden"
            ]
        ),

        critic_hidden=int(
            cfg["model"][
                "critic_hidden"
            ]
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

    )


    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )


    model.eval()


    return (
        model,
        cfg,
    )


# ============================================================
# SAC MODEL LOADER
# ============================================================

def build_sac_model(
    checkpoint_path,
):

    checkpoint = torch.load(

        checkpoint_path,

        map_location="cpu",

        weights_only=False,

    )


    cfg = copy.deepcopy(
        checkpoint["config"]
    )


    # SAC must remain non-projected.
    cfg["env"][
        "enable_action_projection"
    ] = False


    env = MultiEchelonInventoryEnv(

        cfg["env"],

        seed=int(
            cfg["seed"]
        ),

    )


    actor = SACActor(

        obs_dim=int(
            checkpoint[
                "obs_dim"
            ]
        ),

        action_dim=int(
            checkpoint[
                "action_dim"
            ]
        ),

        hidden=int(
            checkpoint[
                "hidden"
            ]
        ),

        max_order=env.max_order,

    )


    actor.load_state_dict(

        checkpoint[
            "actor_state_dict"
        ]

    )


    actor.eval()


    return (
        actor,
        cfg,
    )


# ============================================================
# DETERMINISTIC ACTIONS
# ============================================================

def ppo_action(
    model,
    obs,
    max_order,
):

    flat = torch.tensor(

        obs["flat"],

        dtype=torch.float32,

    ).unsqueeze(0)


    hist = torch.tensor(

        obs[
            "customer_demand_hist"
        ],

        dtype=torch.float32,

    ).unsqueeze(0)


    with torch.no_grad():

        dist = model.action_dist(

            flat,
            hist,

        )


        # Deterministic Beta mean
        action = (

            dist.mean

            * max_order

        )


    return (

        action
        .squeeze(0)
        .cpu()
        .numpy()

    )


def sac_action(
    actor,
    obs,
):

    x = torch.tensor(

        obs_vector(obs),

        dtype=torch.float32,

    ).unsqueeze(0)


    with torch.no_grad():

        action = actor.deterministic(
            x
        )


    return (

        action
        .squeeze(0)
        .cpu()
        .numpy()

    )


# ============================================================
# EPISODE EVALUATION
# ============================================================

def evaluate_policy(
    method,
    training_seed,
    cfg,
    traces,
    policy_type,
    model=None,
    baseline=None,
):

    """
    All methods use a FIXED evaluation service penalty.

    This prevents the learned training-time penalty value from
    changing the final objective merely because algorithms ended
    training with different Lagrange/service weights.
    """

    env_cfg = copy.deepcopy(
        cfg["env"]
    )


    env = MultiEchelonInventoryEnv(

        env_cfg,

        seed=123,

    )


    # --------------------------------------------------------
    # COMMON evaluation reward definition
    # --------------------------------------------------------

    fixed_service_penalty = float(

        env_cfg.get(
            "safety",
            {},
        ).get(
            "service_penalty_init",
            5.0,
        )

    )


    env.service_penalty = (
        fixed_service_penalty
    )


    rows = []


    for tr in traces:

        ep = int(
            tr["episode"]
        )


        env.set_exogenous_trace(

            demand_trace=
                tr["demand"],

            lead_time_trace=
                tr["lead_times"],

        )


        obs, _ = env.reset(
            seed=900000 + ep
        )


        # Reset again after reset because reset preserves but
        # does not reset service_penalty to config value.
        env.service_penalty = (
            fixed_service_penalty
        )


        if (
            baseline is not None
            and hasattr(
                baseline,
                "reset",
            )
        ):

            baseline.reset()


        done = False


        attempted_excess_units = 0.0

        projection_l1_units = 0.0

        projection_intervention_steps = 0


        last_info = {}


        while not done:


            # ------------------------------------------------
            # ACTION
            # ------------------------------------------------

            if policy_type == "ppo":

                action = ppo_action(

                    model,
                    obs,
                    env.max_order,

                )


            elif policy_type == "sac":

                action = sac_action(

                    model,
                    obs,

                )


            elif policy_type == "baseline":

                action = baseline.act(

                    env.export_state()

                )


            else:

                raise ValueError(
                    policy_type
                )


            # ------------------------------------------------
            # ENVIRONMENT
            # ------------------------------------------------

            obs, reward, done, info = (

                env.step(
                    action
                )

            )


            attempted_excess_units += float(

                info.get(
                    "attempted_capacity_excess_units_step",
                    0.0,
                )

            )


            raw = np.asarray(

                info.get(
                    "raw_action",
                    action,
                ),

                dtype=float,

            )


            executed = np.asarray(

                info.get(
                    "projected_action",
                    action,
                ),

                dtype=float,

            )


            projection_difference = float(

                np.sum(
                    np.abs(
                        raw
                        - executed
                    )
                )

            )


            projection_l1_units += (
                projection_difference
            )


            if (
                projection_difference
                > 1e-8
            ):

                projection_intervention_steps += 1


            last_info = info


        summary = last_info.get(

            "episode_summary",

            {}

        )


        holding = float(

            summary.get(
                "holding_cost",
                np.nan,
            )

        )


        ordering = float(

            summary.get(
                "ordering_cost",
                np.nan,
            )

        )


        stockout = float(

            summary.get(
                "stockout_cost",
                np.nan,
            )

        )


        smoothness = float(

            summary.get(
                "smoothness_cost",
                np.nan,
            )

        )


        # Pure operating economics, excluding adaptive safety penalty
        economic_cost = (

            holding
            + ordering
            + stockout
            + smoothness

        )


        episode_reward = float(

            summary.get(
                "episode_reward",
                np.nan,
            )

        )


        row = {

            "method":
                method,

            "training_seed":
                training_seed,

            "episode":
                ep,

            # Common fixed evaluation objective
            "objective_cost":
                -episode_reward,

            # Economics without service/capacity penalty terms
            "economic_cost":
                economic_cost,

            "episode_reward":
                episode_reward,

            "holding_cost":
                holding,

            "ordering_cost":
                ordering,

            "stockout_cost":
                stockout,

            "smoothness_cost":
                smoothness,

            "fill_rate":
                float(
                    summary.get(
                        "fill_rate",
                        np.nan,
                    )
                ),

            "same_period_fill_rate":
                float(
                    summary.get(
                        "same_period_fill_rate",
                        np.nan,
                    )
                ),

            "mean_inventory":
                float(
                    summary.get(
                        "mean_inventory",
                        np.nan,
                    )
                ),

            "mean_customer_backlog":
                float(
                    summary.get(
                        "mean_customer_backlog",
                        np.nan,
                    )
                ),

            "mean_system_backlog":
                float(
                    summary.get(
                        "mean_system_backlog",
                        np.nan,
                    )
                ),

            "backlog_incidence_rate":
                float(
                    summary.get(
                        "backlog_incidence_rate",
                        np.nan,
                    )
                ),

            "arrival_rejected_units":
                float(
                    summary.get(
                        "arrival_rejected_units",
                        0.0,
                    )
                ),

            "arrival_rejection_events":
                float(
                    summary.get(
                        "arrival_rejection_events",
                        0.0,
                    )
                ),

            "attempted_capacity_violations":
                float(
                    summary.get(
                        "attempted_capacity_violations",
                        0.0,
                    )
                ),

            "attempted_capacity_excess_units":
                attempted_excess_units,

            "actual_capacity_violations":
                float(
                    summary.get(
                        "actual_capacity_violations",
                        0.0,
                    )
                ),

            "projection_intervention_steps":
                projection_intervention_steps,

            "projection_l1_units":
                projection_l1_units,

        }


        for i in range(
            env.N
        ):

            row[
                f"bullwhip_echelon_{i}"
            ] = float(

                summary.get(
                    f"bullwhip_echelon_{i}",
                    np.nan,
                )

            )


        rows.append(
            row
        )


    return pd.DataFrame(
        rows
    )


# ============================================================
# VALID OUTPUT CHECK
# ============================================================

def evaluation_complete(
    path,
):

    path = Path(path)

    if not path.exists():
        return False


    try:

        df = pd.read_csv(
            path
        )

        return (

            len(df)
            == N_EVAL_EPISODES

            and df[
                "episode"
            ].nunique()
            == N_EVAL_EPISODES

        )


    except Exception:

        return False


# ============================================================
# MAIN
# ============================================================

def main():

    base_cfg = load_yaml(
        BASE_CONFIG
    )


    traces = generate_common_traces(

        base_cfg["env"],

        episodes=
            N_EVAL_EPISODES,

        base_seed=123,

    )


    # ========================================================
    # RL METHODS
    # ========================================================

    for seed in SEEDS:


        # ----------------------------------------------------
        # PROJECTED PPO
        # ----------------------------------------------------

        output = (

            RAW_DIR
            / f"projected_ppo_seed_{seed}.csv"

        )


        if evaluation_complete(
            output
        ):

            print(
                "SKIP completed:",
                output
            )


        else:

            checkpoint = (

                Path("outputs")

                / (
                    "projected_ppo_"
                    f"seed_{seed}"
                )

                / "final_model.pt"

            )


            model, cfg = build_ppo_model(

                checkpoint,

                projection=True,

            )


            df = evaluate_policy(

                method=
                    "Projected PPO",

                training_seed=
                    seed,

                cfg=
                    cfg,

                traces=
                    traces,

                policy_type=
                    "ppo",

                model=
                    model,

            )


            df.to_csv(
                output,
                index=False,
            )


            print(
                "SAVED:",
                output
            )


        # ----------------------------------------------------
        # PPO WITHOUT PROJECTION
        # ----------------------------------------------------

        output = (

            RAW_DIR
            / f"ppo_no_projection_seed_{seed}.csv"

        )


        if evaluation_complete(
            output
        ):

            print(
                "SKIP completed:",
                output
            )


        else:

            checkpoint = (

                Path("outputs")

                / (
                    "ppo_no_projection_"
                    f"seed_{seed}"
                )

                / "final_model.pt"

            )


            model, cfg = build_ppo_model(

                checkpoint,

                projection=False,

            )


            df = evaluate_policy(

                method=
                    "PPO-NoProjection",

                training_seed=
                    seed,

                cfg=
                    cfg,

                traces=
                    traces,

                policy_type=
                    "ppo",

                model=
                    model,

            )


            df.to_csv(
                output,
                index=False,
            )


            print(
                "SAVED:",
                output
            )


        # ----------------------------------------------------
        # PPO-LAGRANGIAN
        # ----------------------------------------------------

        output = (

            RAW_DIR
            / f"ppo_lagrangian_seed_{seed}.csv"

        )


        if evaluation_complete(
            output
        ):

            print(
                "SKIP completed:",
                output
            )


        else:

            checkpoint = (

                Path("outputs")

                / (
                    "ppo_lagrangian_"
                    f"seed_{seed}"
                )

                / "final_model.pt"

            )


            model, cfg = build_ppo_model(

                checkpoint,

                projection=False,

            )


            df = evaluate_policy(

                method=
                    "PPO-Lagrangian",

                training_seed=
                    seed,

                cfg=
                    cfg,

                traces=
                    traces,

                policy_type=
                    "ppo",

                model=
                    model,

            )


            df.to_csv(
                output,
                index=False,
            )


            print(
                "SAVED:",
                output
            )


        # ----------------------------------------------------
        # SAC
        # ----------------------------------------------------

        output = (

            RAW_DIR
            / f"sac_seed_{seed}.csv"

        )


        if evaluation_complete(
            output
        ):

            print(
                "SKIP completed:",
                output
            )


        else:

            checkpoint = (

                Path("outputs")

                / (
                    "sac_"
                    f"seed_{seed}"
                )

                / "final_model.pt"

            )


            actor, cfg = build_sac_model(
                checkpoint
            )


            df = evaluate_policy(

                method=
                    "SAC",

                training_seed=
                    seed,

                cfg=
                    cfg,

                traces=
                    traces,

                policy_type=
                    "sac",

                model=
                    actor,

            )


            df.to_csv(
                output,
                index=False,
            )


            print(
                "SAVED:",
                output
            )


    # ========================================================
    # CLASSICAL POLICIES
    #
    # Keep the original capacity-aware implementation used in
    # the submitted manuscript.
    # ========================================================

    env_template = MultiEchelonInventoryEnv(

        base_cfg["env"],

        seed=123,

    )


    bcfg = base_cfg[
        "baselines"
    ]


    baselines = {


        "Tuned (s,S)": SSPolicy(

            s_levels=
                bcfg[
                    "ss_s_levels"
                ],

            S_levels=
                bcfg[
                    "ss_S_levels"
                ],

            max_order=
                env_template.max_order,

        ),


        "Demand smoothing":
            DemandSmoothingPolicy(

                num_echelons=
                    env_template.N,

                max_order=
                    env_template.max_order,

                cover_periods=
                    bcfg[
                        "cover_periods"
                    ],

                safety_stock=
                    bcfg[
                        "safety_stock"
                    ],

                demand_smoothing_alpha=
                    float(
                        bcfg[
                            "demand_smoothing_alpha"
                        ]
                    ),

                init_forecast=
                    float(
                        bcfg[
                            "init_forecast"
                        ]
                    ),

            ),


        "Order-up-to":
            OrderUpToPolicy(

                targets=
                    bcfg[
                        "order_up_to_targets"
                    ],

                max_order=
                    env_template.max_order,

            ),

    }


    for name, policy in baselines.items():


        safe_name = (

            name.lower()

            .replace(
                " ",
                "_",
            )

            .replace(
                "(",
                "",
            )

            .replace(
                ")",
                "",
            )

            .replace(
                ",",
                "",
            )

        )


        output = (

            RAW_DIR

            / f"classical_{safe_name}.csv"

        )


        if evaluation_complete(
            output
        ):

            print(
                "SKIP completed:",
                output
            )

            continue


        cfg = copy.deepcopy(
            base_cfg
        )


        # Preserve original submitted classical-policy protocol.
        cfg["env"][
            "enable_action_projection"
        ] = False


        df = evaluate_policy(

            method=
                name,

            training_seed=
                -1,

            cfg=
                cfg,

            traces=
                traces,

            policy_type=
                "baseline",

            baseline=
                policy,

        )


        df.to_csv(
            output,
            index=False,
        )


        print(
            "SAVED:",
            output
        )


    # ========================================================
    # COMBINE EVERYTHING
    # ========================================================

    files = sorted(

        RAW_DIR.glob(
            "*.csv"
        )

    )


    all_results = pd.concat(

        [
            pd.read_csv(p)
            for p
            in files
        ],

        ignore_index=True,

    )


    all_path = (

        OUTDIR
        / "all_episode_results.csv"

    )


    all_results.to_csv(

        all_path,

        index=False,

    )


    print(
        "\nFinal combined file:"
    )

    print(
        all_path
    )


if __name__ == "__main__":

    main()