from __future__ import annotations

from pathlib import Path
import copy
import re

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.baselines import (
    OrderUpToPolicy,
    DemandSmoothingPolicy,
    SSPolicy,
)

# ============================================================
# SHARED NOMINAL EVALUATION FUNCTIONS
# ============================================================

from evaluate_nominal import (
    load_yaml,
    generate_common_traces,
    build_ppo_model,
    build_sac_model,
    evaluate_policy,
)


# ============================================================
# SETTINGS
# ============================================================

SEEDS = [
    123,
    231,
    321,
    777,
    999,
]

N_EVAL_EPISODES = 20

BASE_CONFIG = (
    "config_nominal.yaml"
)

OOD_CONFIG = (
    "generated_configs/"
    "ood_scenarios/"
    "ood_scenarios.yaml"
)

OUTDIR = Path(
    "outputs/ood_evaluation"
)

RAW_DIR = (
    OUTDIR
    / "per_method_seed"
)

FIG_DIR = (
    OUTDIR
    / "figures"
)


for p in [
    OUTDIR,
    RAW_DIR,
    FIG_DIR,
]:

    p.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# METHOD ORDER
# ============================================================

METHODS = [

    "Projected PPO",

    "SAC",

    "PPO-Lagrangian",

    "PPO-NoProjection",

    "Tuned (s,S)",

    "Demand smoothing",

    "Order-up-to",

]


RL_METHODS = [

    "Projected PPO",

    "SAC",

    "PPO-Lagrangian",

    "PPO-NoProjection",

]


SHORT = {

    "Projected PPO":
        "Projected PPO",

    "SAC":
        "SAC",

    "PPO-Lagrangian":
        "PPO-Lag.",

    "PPO-NoProjection":
        "PPO-NoProj.",

    "Tuned (s,S)":
        "Tuned (s,S)",

    "Demand smoothing":
        "Demand smoothing",

    "Order-up-to":
        "Order-up-to",

}


# ============================================================
# PLOT STYLE
# ============================================================

plt.rcParams.update({

    "font.family":
        "serif",

    "font.serif":
        [
            "Times New Roman",
            "Times",
            "DejaVu Serif",
        ],

    "font.size":
        10,

    "axes.labelsize":
        10,

    "axes.titlesize":
        11,

    "legend.fontsize":
        8,

    "figure.dpi":
        150,

    "savefig.dpi":
        600,

})


# ============================================================
# UTILITIES
# ============================================================

def deep_update(
    base,
    override,
):

    """
    Recursively apply scenario overrides while preserving
    all unspecified nominal environment parameters.
    """

    result = copy.deepcopy(
        base
    )


    for key, value in override.items():

        if (
            isinstance(value, dict)
            and isinstance(
                result.get(key),
                dict,
            )
        ):

            result[key] = deep_update(
                result[key],
                value,
            )

        else:

            result[key] = copy.deepcopy(
                value
            )


    return result


def safe_name(
    text,
):

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9]+",
        "_",
        text,
    )

    return text.strip(
        "_"
    )


def evaluation_complete(
    path,
):

    path = Path(path)

    if not path.exists():
        return False


    try:

        x = pd.read_csv(
            path
        )

        return (

            len(x)
            == N_EVAL_EPISODES

            and x[
                "episode"
            ].nunique()
            == N_EVAL_EPISODES

        )

    except Exception:

        return False


def validate_scenarios(
    scenarios,
):

    required = [

        "High demand mean",

        "Long lead time",

        "Tight capacity + long lead",

    ]


    for name in required:

        if name not in scenarios:

            raise RuntimeError(
                f"Missing OOD scenario: {name}"
            )

        override = scenarios[
            name
        ].get(
            "env_overrides",
            {},
        )

        if not override:

            raise RuntimeError(
                f"\n{name} has no environment overrides.\n"
                "Do not run the OOD experiment until the exact "
                "original scenario parameters have been copied "
                "from the previous OOD code."
            )


# ============================================================
# CHECKPOINT PATHS
# ============================================================

def ppo_checkpoint(
    method,
    seed,
):

    if method == "Projected PPO":

        return Path(
            "outputs/"
            f"projected_ppo_seed_{seed}/"
            "final_model.pt"
        )


    if method == "PPO-NoProjection":

        return Path(
            "outputs/"
            f"ppo_no_projection_seed_{seed}/"
            "final_model.pt"
        )


    if method == "PPO-Lagrangian":

        return Path(
            "outputs/"
            f"ppo_lagrangian_seed_{seed}/"
            "final_model.pt"
        )


    raise ValueError(
        method
    )


def sac_checkpoint(
    seed,
):

    return Path(
        "outputs/"
        f"sac_seed_{seed}/"
        "final_model.pt"
    )


# ============================================================
# CLASSICAL BASELINES
# ============================================================

def build_classical_policies(
    base_cfg,
):

    env_template = (
        MultiEchelonInventoryEnv(

            base_cfg["env"],

            seed=123,

        )
    )


    bcfg = (
        base_cfg[
            "baselines"
        ]
    )


    return {


        "Tuned (s,S)":

            SSPolicy(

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


# ============================================================
# RUN ONE OOD SCENARIO
# ============================================================

def evaluate_scenario(
    scenario_name,
    scenario_spec,
    base_cfg,
    scenario_index,
):

    print("\n")
    print("=" * 90)
    print(
        "OOD SCENARIO:",
        scenario_name
    )
    print("=" * 90)


    # --------------------------------------------------------
    # BUILD SCENARIO ENVIRONMENT
    # --------------------------------------------------------

    scenario_cfg = copy.deepcopy(
        base_cfg
    )


    scenario_cfg["env"] = deep_update(

        base_cfg["env"],

        scenario_spec[
            "env_overrides"
        ],

    )


    print(
        "\nScenario overrides:"
    )

    print(
        yaml.safe_dump(
            scenario_spec[
                "env_overrides"
            ],
            sort_keys=False,
        )
    )


    # --------------------------------------------------------
    # COMMON 20 OOD STOCHASTIC TRACES
    # --------------------------------------------------------

    traces = generate_common_traces(

        scenario_cfg["env"],

        episodes=
            N_EVAL_EPISODES,

        # Distinct but reproducible stream per OOD scenario.
        base_seed=
            70000
            + 1000
            * scenario_index,

    )


    # ========================================================
    # RL METHODS
    # ========================================================

    for seed in SEEDS:


        # ----------------------------------------------------
        # PROJECTED PPO
        # ----------------------------------------------------

        method = (
            "Projected PPO"
        )


        output = (

            RAW_DIR
            / (
                f"{safe_name(scenario_name)}__"
                f"projected_ppo__seed_{seed}.csv"
            )

        )


        if not evaluation_complete(
            output
        ):

            model, trained_cfg = (

                build_ppo_model(

                    ppo_checkpoint(
                        method,
                        seed,
                    ),

                    projection=True,

                )

            )


            cfg = copy.deepcopy(
                trained_cfg
            )


            cfg["env"] = copy.deepcopy(
                scenario_cfg["env"]
            )


            cfg["env"][
                "enable_action_projection"
            ] = True


            result = evaluate_policy(

                method=
                    method,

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


            result[
                "scenario"
            ] = scenario_name


            result.to_csv(
                output,
                index=False,
            )


            print(
                "Saved:",
                output
            )

        else:

            print(
                "SKIP:",
                output
            )


        # ----------------------------------------------------
        # PPO-NOPROJECTION
        # ----------------------------------------------------

        method = (
            "PPO-NoProjection"
        )


        output = (

            RAW_DIR
            / (
                f"{safe_name(scenario_name)}__"
                f"ppo_no_projection__seed_{seed}.csv"
            )

        )


        if not evaluation_complete(
            output
        ):

            model, trained_cfg = (

                build_ppo_model(

                    ppo_checkpoint(
                        method,
                        seed,
                    ),

                    projection=False,

                )

            )


            cfg = copy.deepcopy(
                trained_cfg
            )


            cfg["env"] = copy.deepcopy(
                scenario_cfg["env"]
            )


            cfg["env"][
                "enable_action_projection"
            ] = False


            result = evaluate_policy(

                method=
                    method,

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


            result[
                "scenario"
            ] = scenario_name


            result.to_csv(
                output,
                index=False,
            )


            print(
                "Saved:",
                output
            )

        else:

            print(
                "SKIP:",
                output
            )


        # ----------------------------------------------------
        # PPO-LAGRANGIAN
        # ----------------------------------------------------

        method = (
            "PPO-Lagrangian"
        )


        output = (

            RAW_DIR
            / (
                f"{safe_name(scenario_name)}__"
                f"ppo_lagrangian__seed_{seed}.csv"
            )

        )


        if not evaluation_complete(
            output
        ):

            model, trained_cfg = (

                build_ppo_model(

                    ppo_checkpoint(
                        method,
                        seed,
                    ),

                    projection=False,

                )

            )


            cfg = copy.deepcopy(
                trained_cfg
            )


            cfg["env"] = copy.deepcopy(
                scenario_cfg["env"]
            )


            cfg["env"][
                "enable_action_projection"
            ] = False


            result = evaluate_policy(

                method=
                    method,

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


            result[
                "scenario"
            ] = scenario_name


            result.to_csv(
                output,
                index=False,
            )


            print(
                "Saved:",
                output
            )

        else:

            print(
                "SKIP:",
                output
            )


        # ----------------------------------------------------
        # SAC
        # ----------------------------------------------------

        method = (
            "SAC"
        )


        output = (

            RAW_DIR
            / (
                f"{safe_name(scenario_name)}__"
                f"sac__seed_{seed}.csv"
            )

        )


        if not evaluation_complete(
            output
        ):

            actor, trained_cfg = (

                build_sac_model(

                    sac_checkpoint(
                        seed
                    )

                )

            )


            cfg = copy.deepcopy(
                trained_cfg
            )


            cfg["env"] = copy.deepcopy(
                scenario_cfg["env"]
            )


            cfg["env"][
                "enable_action_projection"
            ] = False


            result = evaluate_policy(

                method=
                    method,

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


            result[
                "scenario"
            ] = scenario_name


            result.to_csv(
                output,
                index=False,
            )


            print(
                "Saved:",
                output
            )

        else:

            print(
                "SKIP:",
                output
            )


    # ========================================================
    # CLASSICAL POLICIES
    # ========================================================

    policies = build_classical_policies(
        base_cfg
    )


    for method, policy in (
        policies.items()
    ):

        output = (

            RAW_DIR
            / (
                f"{safe_name(scenario_name)}__"
                f"{safe_name(method)}.csv"
            )

        )


        if evaluation_complete(
            output
        ):

            print(
                "SKIP:",
                output
            )

            continue


        cfg = copy.deepcopy(
            scenario_cfg
        )


        # Preserve the main-study execution protocol
        # for classical policies.
        cfg["env"][
            "enable_action_projection"
        ] = False


        result = evaluate_policy(

            method=
                method,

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


        result[
            "scenario"
        ] = scenario_name


        result.to_csv(
            output,
            index=False,
        )


        print(
            "Saved:",
            output
        )


# ============================================================
# COMBINE ALL FILES
# ============================================================

def combine_results():

    files = sorted(

        RAW_DIR.glob(
            "*.csv"
        )

    )


    if not files:

        raise RuntimeError(
            "No OOD result files found."
        )


    out = pd.concat(

        [
            pd.read_csv(p)
            for p in files
        ],

        ignore_index=True,

    )


    path = (

        OUTDIR
        / "all_ood_episode_results.csv"

    )


    out.to_csv(
        path,
        index=False,
    )


    print(
        "\nCombined:",
        path
    )


    return out


# ============================================================
# SUMMARY TABLE
# ============================================================

def build_table(
    df,
):

    metrics = [

        "objective_cost",

        "fill_rate",

        "same_period_fill_rate",

        "mean_customer_backlog",

        "bullwhip_echelon_2",

        "arrival_rejected_units",

        "actual_capacity_violations",

    ]


    summary = (

        df
        .groupby(
            [
                "scenario",
                "method",
            ],
            as_index=False,
        )[metrics]

        .mean()

    )


    path = (

        OUTDIR
        / "ood_method_summary.csv"

    )


    summary.to_csv(
        path,
        index=False,
    )


    print(
        "Saved:",
        path
    )


    return summary


# ============================================================
# FIGURES 9 AND 10
# ============================================================

def make_figures(
    summary,
):

    scenario_order = [

        "High demand mean",

        "Long lead time",

        "Tight capacity + long lead",

    ]


    markers = [
        "o",
        "s",
        "^",
        "D",
        "v",
        "P",
        "X",
    ]


    # --------------------------------------------------------
    # FIGURE 9: OBJECTIVE COST
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9.5, 6)
    )


    for method, marker in zip(
        METHODS,
        markers,
    ):

        x = (

            summary[
                summary["method"]
                == method
            ]

            .set_index(
                "scenario"
            )

            .reindex(
                scenario_order
            )

        )


        ax.plot(

            scenario_order,

            x[
                "objective_cost"
            ],

            marker=
                marker,

            linewidth=1.5,

            label=
                SHORT[method],

        )


    ax.set_ylabel(
        "Objective cost"
    )


    ax.set_xlabel(
        "OOD scenario"
    )


    ax.set_yscale(
        "log"
    )


    ax.grid(
        alpha=0.25
    )


    ax.legend(

        frameon=False,

        ncol=2,

    )


    plt.xticks(
        rotation=15,
        ha="right",
    )


    fig.tight_layout()


    fig.savefig(

        FIG_DIR
        / "Fig9_OOD_Objective_Cost_All_Methods.png",

        bbox_inches="tight",

    )


    fig.savefig(

        FIG_DIR
        / "Fig9_OOD_Objective_Cost_All_Methods.pdf",

        bbox_inches="tight",

    )


    plt.close(fig)


    # --------------------------------------------------------
    # FIGURE 10:
    # EVENTUAL + IMMEDIATE SERVICE IN ONE FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(12, 5),

        sharey=True,

    )


    for method, marker in zip(
        METHODS,
        markers,
    ):

        x = (

            summary[
                summary["method"]
                == method
            ]

            .set_index(
                "scenario"
            )

            .reindex(
                scenario_order
            )

        )


        axes[0].plot(

            scenario_order,

            x[
                "fill_rate"
            ],

            marker=
                marker,

            linewidth=1.5,

            label=
                SHORT[method],

        )


        axes[1].plot(

            scenario_order,

            x[
                "same_period_fill_rate"
            ],

            marker=
                marker,

            linewidth=1.5,

            label=
                SHORT[method],

        )


    axes[0].set_title(
        "(a) Eventual fill rate"
    )


    axes[1].set_title(
        "(b) Immediate fill rate"
    )


    axes[0].set_ylabel(
        "Fill rate"
    )


    for ax in axes:

        ax.set_ylim(
            0,
            1.02,
        )

        ax.grid(
            alpha=0.25
        )

        ax.tick_params(

            axis="x",

            rotation=18,

        )


    axes[1].legend(

        frameon=False,

        fontsize=8,

    )


    fig.tight_layout()


    fig.savefig(

        FIG_DIR
        / "Fig10_OOD_Service_All_Methods.png",

        bbox_inches="tight",

    )


    fig.savefig(

        FIG_DIR
        / "Fig10_OOD_Service_All_Methods.pdf",

        bbox_inches="tight",

    )


    plt.close(fig)


# ============================================================
# OOD RL SEED-LEVEL SUMMARY
# ============================================================

def build_seed_summary(
    df,
):

    rl = df[
        df["method"].isin(
            RL_METHODS
        )
    ].copy()


    metrics = [

        "objective_cost",

        "fill_rate",

        "same_period_fill_rate",

        "mean_customer_backlog",

        "bullwhip_echelon_2",

        "arrival_rejected_units",

    ]


    out = (

        rl
        .groupby(
            [
                "scenario",
                "method",
                "training_seed",
            ],
            as_index=False,
        )[metrics]

        .mean()

    )


    path = (

        OUTDIR
        / "OOD_RL_Seed_Level_Summary.csv"

    )


    out.to_csv(
        path,
        index=False,
    )


    print(
        "Saved:",
        path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    base_cfg = load_yaml(
        BASE_CONFIG
    )


    with open(
        OOD_CONFIG,
        "r",
        encoding="utf-8",
    ) as f:

        ood_cfg = yaml.safe_load(
            f
        )


    scenarios = (
        ood_cfg[
            "scenarios"
        ]
    )


    validate_scenarios(
        scenarios
    )


    for scenario_index, (
        scenario_name,
        scenario_spec,
    ) in enumerate(
        scenarios.items(),
        start=1,
    ):

        evaluate_scenario(

            scenario_name=
                scenario_name,

            scenario_spec=
                scenario_spec,

            base_cfg=
                base_cfg,

            scenario_index=
                scenario_index,

        )


    df = combine_results()


    summary = build_table(
        df
    )


    build_seed_summary(
        df
    )


    make_figures(
        summary
    )


    print("\n")
    print("=" * 90)
    print("OOD EVALUATION COMPLETE")
    print("=" * 90)


    print(
        "\nRows per scenario/method:"
    )

    print(

        df
        .groupby(
            [
                "scenario",
                "method",
            ]
        )
        .size()

    )


    print(
        "\nMain OOD summary:"
    )

    print(
        summary.to_string(
            index=False
        )
    )


if __name__ == "__main__":

    main()