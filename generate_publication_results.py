# ============================================================
# MANUSCRIPT OUTPUT GENERATOR
#
# Uses:
#   corrected nominal evaluation:
#   outputs/nominal_evaluation/all_episode_results.csv
#
#   corrected OOD evaluation:
#   outputs/ood_evaluation/all_ood_episode_results.csv
#
# IMPORTANT:
# Classical policies must have:
#   projection_intervention_steps = 0
#   projection_l1_units = 0
#
# Generates corrected:
#   Table 5
#   Table 6
#   Table 7
#   Table 9
#   Table 10
#   Table C1
#   Table C2
#
#   Figures 3, 4, 5, 6, 9, 10, 11
#
# Table 8 and Figs. 7–8 are NOT regenerated.
# Appendix Fig. A1 is NOT regenerated.
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats


# ============================================================
# 1. PATHS
# ============================================================

NOMINAL_FILE = Path(
    "outputs/nominal_evaluation/"
    "all_episode_results.csv"
)

OOD_FILE = Path(
    "outputs/ood_evaluation/"
    "all_ood_episode_results.csv"
)

OUTDIR = Path(
    "outputs/publication_results"
)

TABLE_DIR = OUTDIR / "tables"
FIG_DIR = OUTDIR / "figures"

TABLE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. CONSTANTS
# ============================================================

EPS_RHO = 0.01


RL_METHODS = [

    "Projected PPO",

    "SAC",

    "PPO-Lagrangian",

    "PPO-NoProjection",

]


CLASSICAL_METHODS = [

    "Tuned (s,S)",

    "Demand smoothing",

    "Order-up-to",

]


METHOD_ORDER = [

    "Projected PPO",

    "SAC",

    "PPO-Lagrangian",

    "PPO-NoProjection",

    "Tuned (s,S)",

    "Demand smoothing",

    "Order-up-to",

]


SCENARIO_ORDER = [

    "High demand mean",

    "Long lead time",

    "Tight capacity + long lead",

]


PLOT_LABEL = {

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
# 3. PLOT STYLE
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

    "legend.fontsize":
        8,

    "figure.dpi":
        150,

    "savefig.dpi":
        600,

})


# ============================================================
# 4. LOAD DATA
# ============================================================

nom = pd.read_csv(
    NOMINAL_FILE
)

ood = pd.read_csv(
    OOD_FILE
)


print(
    "Nominal shape:",
    nom.shape
)

print(
    "OOD shape:",
    ood.shape
)


# ============================================================
# 5. HARD VALIDATION
# ============================================================

required_columns = {

    "method",

    "training_seed",

    "episode",

    "objective_cost",

    "economic_cost",

    "holding_cost",

    "ordering_cost",

    "stockout_cost",

    "smoothness_cost",

    "fill_rate",

    "same_period_fill_rate",

    "mean_inventory",

    "mean_customer_backlog",

    "arrival_rejected_units",

    "arrival_rejection_events",

    "attempted_capacity_violations",

    "actual_capacity_violations",

    "projection_intervention_steps",

    "projection_l1_units",

    "bullwhip_echelon_0",

    "bullwhip_echelon_1",

    "bullwhip_echelon_2",

}


missing = (
    required_columns
    - set(
        nom.columns
    )
)

assert not missing, (
    f"Missing nominal columns: "
    f"{missing}"
)


missing = (
    required_columns
    - set(
        ood.columns
    )
)

assert not missing, (
    f"Missing OOD columns: "
    f"{missing}"
)


assert (
    set(
        METHOD_ORDER
    )
    ==
    set(
        nom[
            "method"
        ].unique()
    )
)


assert (
    set(
        METHOD_ORDER
    )
    ==
    set(
        ood[
            "method"
        ].unique()
    )
)


assert (
    set(
        SCENARIO_ORDER
    )
    ==
    set(
        ood[
            "scenario"
        ].unique()
    )
)


# ============================================================
# 5A. NOMINAL ROW COUNTS
# ============================================================

nom_counts = (
    nom
    .groupby(
        "method"
    )
    .size()
)


for method in RL_METHODS:

    assert (
        nom_counts[
            method
        ]
        == 250
    ), (
        f"{method}: expected 250 rows, "
        f"got {nom_counts[method]}"
    )


for method in CLASSICAL_METHODS:

    assert (
        nom_counts[
            method
        ]
        == 50
    ), (
        f"{method}: expected 50 rows, "
        f"got {nom_counts[method]}"
    )


# ============================================================
# 5B. OOD ROW COUNTS
# ============================================================

for scenario in SCENARIO_ORDER:

    d = ood[
        ood[
            "scenario"
        ]
        == scenario
    ]

    counts = (
        d
        .groupby(
            "method"
        )
        .size()
    )


    for method in RL_METHODS:

        assert (
            counts[
                method
            ]
            == 100
        )


    for method in CLASSICAL_METHODS:

        assert (
            counts[
                method
            ]
            == 20
        )


# ============================================================
# 5C. CRITICAL PROJECTION AUDIT
# ============================================================

for label, df in [

    (
        "NOMINAL",
        nom,
    ),

    (
        "OOD",
        ood,
    ),

]:

    classical = df[
        df[
            "method"
        ].isin(
            CLASSICAL_METHODS
        )
    ]


    assert np.allclose(

        classical[
            "projection_intervention_steps"
        ],

        0.0,

    ), (
        f"{label}: classical policies still "
        "show projection intervention."
    )


    assert np.allclose(

        classical[
            "projection_l1_units"
        ],

        0.0,

    ), (
        f"{label}: classical policies still "
        "show projection modification."
    )


# Proposed method should actually use projection.

assert (

    nom.loc[
        nom[
            "method"
        ]
        ==
        "Projected PPO",

        "projection_intervention_steps",

    ].mean()

    > 0

)


# Receiver-side guard should maintain actual overflow = 0.

assert np.allclose(

    nom[
        "actual_capacity_violations"
    ],

    0.0,

)

assert np.allclose(

    ood[
        "actual_capacity_violations"
    ],

    0.0,

)


print("\n")
print("=" * 80)
print(
    "VALIDATION PASSED:"
)
print(
    "classical policies have projection OFF"
)
print(
    "and the receiver guard remains effective."
)
print("=" * 80)


# ============================================================
# 6. HELPERS
# ============================================================

def ci95(
    values,
):

    x = np.asarray(
        pd.Series(
            values
        )
        .dropna(),
        dtype=float,
    )

    if len(x) <= 1:
        return 0.0

    return (

        stats.t.ppf(
            0.975,
            len(x) - 1,
        )

        *

        stats.sem(
            x
        )

    )


def fmt_rejected(
    x,
):

    if abs(x) < EPS_RHO:

        return "≈0"

    if abs(x) >= 1000:

        return (
            f"{x:,.2f}"
        )

    return (
        f"{x:.2f}"
    )


def fmt_p(
    p,
):

    if p < 0.001:

        return (
            f"{p:.2E}"
        )

    return (
        f"{p:.4f}"
    )


def holm_adjust(
    pvalues,
):

    pvalues = np.asarray(
        pvalues,
        dtype=float,
    )

    n = len(
        pvalues
    )

    order = np.argsort(
        pvalues
    )

    adjusted = np.empty(
        n,
        dtype=float,
    )

    running_max = 0.0


    for rank, idx in enumerate(
        order
    ):

        corrected = (

            (n - rank)
            *
            pvalues[
                idx
            ]

        )

        running_max = max(

            running_max,

            corrected,

        )

        adjusted[
            idx
        ] = min(

            running_max,

            1.0,

        )


    return adjusted


def save_table(
    raw,
    formatted,
    name,
):

    raw.to_csv(

        TABLE_DIR
        / f"{name}_raw.csv",

        index=False,

    )


    formatted.to_csv(

        TABLE_DIR
        / f"{name}_formatted.csv",

        index=False,

    )


    print(
        "Saved table:",
        name
    )


def save_figure(
    fig,
    name,
):

    fig.savefig(

        FIG_DIR
        / f"{name}.png",

        dpi=600,

        bbox_inches="tight",

    )


    fig.savefig(

        FIG_DIR
        / f"{name}.pdf",

        bbox_inches="tight",

    )


    plt.close(
        fig
    )


    print(
        "Saved figure:",
        name
    )


# ============================================================
# 7. COMMON-SCENARIO AGGREGATION
# ============================================================
#
# For figures and CIs:
#
# RL:
# average five independently trained policies
# within each common stochastic scenario first.
#
# Classical:
# one value already exists per common scenario.
#
# This gives:
# 50 nominal scenario observations / method
# 20 OOD scenario observations / method / OOD condition.
# ============================================================

scenario_metrics = [

    "objective_cost",

    "fill_rate",

    "same_period_fill_rate",

    "mean_inventory",

    "mean_customer_backlog",

    "arrival_rejected_units",

    "arrival_rejection_events",

    "attempted_capacity_violations",

    "actual_capacity_violations",

    "bullwhip_echelon_0",

    "bullwhip_echelon_1",

    "bullwhip_echelon_2",

]


nom_s = (

    nom

    .groupby(
        [
            "method",
            "episode",
        ],
        as_index=False,
    )[scenario_metrics]

    .mean()

)


ood_s = (

    ood

    .groupby(
        [
            "scenario",
            "method",
            "episode",
        ],
        as_index=False,
    )[scenario_metrics]

    .mean()

)


# ============================================================
# 8. TABLE 5
# Corrected seven-method nominal benchmark
# ============================================================

t4 = (

    nom

    .groupby(
        "method",
        as_index=False,
    )

    .agg(

        objective_cost=
            (
                "objective_cost",
                "mean",
            ),

        eventual_FR=
            (
                "fill_rate",
                "mean",
            ),

        immediate_FR=
            (
                "same_period_fill_rate",
                "mean",
            ),

        mean_backlog=
            (
                "mean_customer_backlog",
                "mean",
            ),

        upstream_BW=
            (
                "bullwhip_echelon_2",
                "mean",
            ),

        rejected_units=
            (
                "arrival_rejected_units",
                "mean",
            ),

        actual_overflow=
            (
                "actual_capacity_violations",
                "mean",
            ),

    )

)


t4[
    "method"
] = pd.Categorical(

    t4[
        "method"
    ],

    METHOD_ORDER,

    ordered=True,

)


t4 = (

    t4
    .sort_values(
        "method"
    )
    .reset_index(
        drop=True
    )

)


t4_formatted = pd.DataFrame({

    "Method":
        t4[
            "method"
        ].astype(str),

    "Training seeds":
        [
            "5"
            if m in RL_METHODS
            else "N/A"

            for m in
            t4[
                "method"
            ].astype(str)
        ],

    "Objective cost ↓":
        t4[
            "objective_cost"
        ].map(
            lambda x:
            f"{x:,.0f}"
        ),

    "Eventual FR ↑":
        t4[
            "eventual_FR"
        ].map(
            lambda x:
            f"{x:.3f}"
        ),

    "Immediate FR ↑":
        t4[
            "immediate_FR"
        ].map(
            lambda x:
            f"{x:.3f}"
        ),

    "Mean backlog ↓":
        t4[
            "mean_backlog"
        ].map(
            lambda x:
            f"{x:,.2f}"
        ),

    "Upstream BW ↓":
        t4[
            "upstream_BW"
        ].map(
            lambda x:
            f"{x:.3f}"
        ),

    "Rejected units ↓":
        t4[
            "rejected_units"
        ].map(
            fmt_rejected
        ),

    "Actual overflow":
        t4[
            "actual_overflow"
        ].map(
            lambda x:
            f"{x:.0f}"
        ),

})


save_table(

    t4,

    t4_formatted,

    "Table5_Seven_Method_Benchmark",

)


# ============================================================
# 9. TABLE 6
#
# Recommended main-paper version:
# learning-based comparisons only.
#
# Classical policies are fixed policies and therefore do not
# constitute independent training-seed replications.
#
# Holm correction is applied over these 15 prespecified
# learning-method comparisons.
# ============================================================

STAT_COMPARATORS = [

    "PPO-NoProjection",

    "PPO-Lagrangian",

    "SAC",

]


STAT_METRICS = {

    "objective_cost":
        "Objective cost",

    "fill_rate":
        "Eventual FR",

    "same_period_fill_rate":
        "Immediate FR",

    "mean_customer_backlog":
        "Mean backlog",

    "arrival_rejected_units":
        "Rejected units",

}


stat_rows = []


for comparator in STAT_COMPARATORS:

    for variable, metric_name in (
        STAT_METRICS.items()
    ):


        projected = (

            nom.loc[

                nom[
                    "method"
                ]
                ==
                "Projected PPO",

                [
                    "training_seed",
                    "episode",
                    variable,
                ],

            ]

            .rename(
                columns={
                    variable:
                        "projected"
                }
            )

        )


        competing = (

            nom.loc[

                nom[
                    "method"
                ]
                ==
                comparator,

                [
                    "training_seed",
                    "episode",
                    variable,
                ],

            ]

            .rename(
                columns={
                    variable:
                        "comparator"
                }
            )

        )


        paired = projected.merge(

            competing,

            on=[
                "training_seed",
                "episode",
            ],

            how="inner",

            validate="one_to_one",

        )


        paired[
            "difference"
        ] = (

            paired[
                "projected"
            ]

            -

            paired[
                "comparator"
            ]

        )


        seed_difference = (

            paired

            .groupby(
                "training_seed"
            )[
                "difference"
            ]

            .mean()

            .sort_index()

        )


        assert (
            len(
                seed_difference
            )
            == 5
        )


        mean_diff = (
            seed_difference.mean()
        )

        sd_diff = (
            seed_difference.std(
                ddof=1
            )
        )


        t_result = (
            stats.ttest_1samp(

                seed_difference,

                popmean=0.0,

            )
        )


        try:

            wilcoxon_p = (

                stats.wilcoxon(

                    seed_difference,

                    zero_method="wilcox",

                    alternative="two-sided",

                    method="exact",

                ).pvalue

            )

        except Exception:

            wilcoxon_p = (

                stats.wilcoxon(

                    seed_difference,

                    zero_method="wilcox",

                    alternative="two-sided",

                    method="auto",

                ).pvalue

            )


        dz = (

            mean_diff
            /
            sd_diff

            if sd_diff > 0

            else np.nan

        )


        stat_rows.append({

            "comparison":
                f"vs {comparator}",

            "metric":
                metric_name,

            "n_seeds":
                5,

            "mean_difference":
                mean_diff,

            "sd_difference":
                sd_diff,

            "paired_t_p":
                t_result.pvalue,

            "wilcoxon_p":
                wilcoxon_p,

            "cohen_dz":
                dz,

        })


t5 = pd.DataFrame(
    stat_rows
)


t5[
    "holm_adjusted_t_p"
] = holm_adjust(

    t5[
        "paired_t_p"
    ]

)


t5_formatted = pd.DataFrame({

    "Comparison (Projected PPO)":
        t5[
            "comparison"
        ],

    "Metric":
        t5[
            "metric"
        ],

    "n seeds":
        t5[
            "n_seeds"
        ],

    "Mean difference (Projected − comparator)":
        t5[
            "mean_difference"
        ].map(
            lambda x:
            f"{x:.6g}"
        ),

    "SD difference":
        t5[
            "sd_difference"
        ].map(
            lambda x:
            f"{x:.6g}"
        ),

    "Paired t p":
        t5[
            "paired_t_p"
        ].map(
            fmt_p
        ),

    "Wilcoxon p":
        t5[
            "wilcoxon_p"
        ].map(
            lambda x:
            f"{x:.4f}"
        ),

    "Cohen dz":
        t5[
            "cohen_dz"
        ].map(
            lambda x:
            f"{x:.4g}"
        ),

    "Holm-adjusted t p":
        t5[
            "holm_adjusted_t_p"
        ].map(
            fmt_p
        ),

})


save_table(

    t5,

    t5_formatted,

    "Table6_RL_Seed_Level_Statistics",

)


# ============================================================
# 10. TABLE 7
# Corrected safety diagnostics — ALL SEVEN METHODS
# ============================================================

t6 = (

    nom

    .groupby(
        "method",
        as_index=False,
    )

    .agg(

        mean_attempted_infeasibility_steps=
            (
                "attempted_capacity_violations",
                "mean",
            ),

        meaningful_rejection_pct=
            (
                "arrival_rejected_units",

                lambda x:
                100.0
                *
                (
                    x > EPS_RHO
                ).mean(),

            ),

        mean_rejected_units=
            (
                "arrival_rejected_units",
                "mean",
            ),

        mean_rejection_events=
            (
                "arrival_rejection_events",
                "mean",
            ),

        actual_overflow_episodes_pct=
            (
                "actual_capacity_violations",

                lambda x:
                100.0
                *
                (
                    x > 0
                ).mean(),

            ),

    )

)


t6[
    "method"
] = pd.Categorical(

    t6[
        "method"
    ],

    METHOD_ORDER,

    ordered=True,

)


t6 = (

    t6

    .sort_values(
        "method"
    )

    .reset_index(
        drop=True
    )

)


t6_formatted = pd.DataFrame({

    "Method":
        t6[
            "method"
        ].astype(str),

    "Mean attempted infeasibility steps":
        t6[
            "mean_attempted_infeasibility_steps"
        ].map(
            lambda x:
            f"{x:.3f}"
        ),

    "Episodes with meaningful rejection (%)":
        t6[
            "meaningful_rejection_pct"
        ].map(
            lambda x:
            f"{x:.1f}"
        ),

    "Mean rejected units":
        t6[
            "mean_rejected_units"
        ].map(
            fmt_rejected
        ),

    "Mean rejection events":
        t6[
            "mean_rejection_events"
        ].map(
            lambda x:
            f"{x:.3f}"
        ),

    "Episodes with actual overflow (%)":
        t6[
            "actual_overflow_episodes_pct"
        ].map(
            lambda x:
            f"{x:.1f}"
        ),

})


save_table(

    t6,

    t6_formatted,

    "Table7_Execution_Feasibility_All_Seven",

)


# ============================================================
# 11. TABLE 9
# Corrected OOD table
# ============================================================

t8 = (

    ood

    .groupby(
        [
            "scenario",
            "method",
        ],
        as_index=False,
    )

    .agg(

        objective_cost=
            (
                "objective_cost",
                "mean",
            ),

        eventual_FR=
            (
                "fill_rate",
                "mean",
            ),

        immediate_FR=
            (
                "same_period_fill_rate",
                "mean",
            ),

        rejected_units=
            (
                "arrival_rejected_units",
                "mean",
            ),

    )

)


t8[
    "scenario"
] = pd.Categorical(

    t8[
        "scenario"
    ],

    SCENARIO_ORDER,

    ordered=True,

)


t8[
    "method"
] = pd.Categorical(

    t8[
        "method"
    ],

    METHOD_ORDER,

    ordered=True,

)


t8 = (

    t8

    .sort_values(
        [
            "scenario",
            "method",
        ]
    )

    .reset_index(
        drop=True
    )

)


t8_formatted = pd.DataFrame({

    "Scenario":
        t8[
            "scenario"
        ].astype(str),

    "Policy":
        t8[
            "method"
        ].astype(str),

    "Objective cost ↓":
        t8[
            "objective_cost"
        ].map(
            lambda x:
            f"{x:,.0f}"
        ),

    "Eventual FR ↑":
        t8[
            "eventual_FR"
        ].map(
            lambda x:
            f"{x:.3f}"
        ),

    "Immediate FR ↑":
        t8[
            "immediate_FR"
        ].map(
            lambda x:
            f"{x:.3f}"
        ),

    "Rejected units ↓":
        t8[
            "rejected_units"
        ].map(
            fmt_rejected
        ),

})


save_table(

    t8,

    t8_formatted,

    "Table9_OOD_All_Seven",

)


# ============================================================
# 12. TABLE 10
# Corrected post-training cost sensitivity
# ============================================================

MULTIPLIERS = [
    0.5,
    1.0,
    2.0,
]


rows = []


for method, g in (
    nom.groupby(
        "method"
    )
):

    row = {
        "method":
            method
    }


    for multiplier in MULTIPLIERS:

        recomputed = (

            g[
                "holding_cost"
            ]

            +

            g[
                "ordering_cost"
            ]

            +

            g[
                "smoothness_cost"
            ]

            +

            multiplier
            *
            g[
                "stockout_cost"
            ]

        )


        row[
            f"mult_{multiplier:.1f}"
        ] = (
            recomputed.mean()
        )


    rows.append(
        row
    )


t9 = pd.DataFrame(
    rows
)


t9[
    "method"
] = pd.Categorical(

    t9[
        "method"
    ],

    METHOD_ORDER,

    ordered=True,

)


t9 = (

    t9

    .sort_values(
        "method"
    )

    .reset_index(
        drop=True
    )

)


t9_formatted = pd.DataFrame({

    "Method":
        t9[
            "method"
        ].astype(str),

    "0.5":
        t9[
            "mult_0.5"
        ].map(
            lambda x:
            f"{x:,.0f}"
        ),

    "1.0":
        t9[
            "mult_1.0"
        ].map(
            lambda x:
            f"{x:,.0f}"
        ),

    "2.0":
        t9[
            "mult_2.0"
        ].map(
            lambda x:
            f"{x:,.0f}"
        ),

})


save_table(

    t9,

    t9_formatted,

    "Table10_Cost_Accounting_Sensitivity",

)


# ============================================================
# 13. TABLE C1
# Corrected degradation relative to nominal benchmark
# ============================================================

metric_columns = [

    "objective_cost",

    "fill_rate",

    "same_period_fill_rate",

    "mean_customer_backlog",

    "arrival_rejected_units",

]


nominal_mean = (

    nom

    .groupby(
        "method"
    )[metric_columns]

    .mean()

)


ood_mean = (

    ood

    .groupby(
        [
            "scenario",
            "method",
        ]
    )[metric_columns]

    .mean()

)


rows = []


for (
    scenario,
    method
), r in ood_mean.iterrows():


    n = nominal_mean.loc[
        method
    ]


    rows.append({

        "scenario":
            scenario,

        "method":
            method,

        "cost_change_pct":

            100.0
            *
            (
                r[
                    "objective_cost"
                ]
                /
                n[
                    "objective_cost"
                ]
                -
                1.0
            ),

        "eventual_FR_change_pp":

            100.0
            *
            (
                r[
                    "fill_rate"
                ]
                -
                n[
                    "fill_rate"
                ]
            ),

        "immediate_FR_change_pp":

            100.0
            *
            (
                r[
                    "same_period_fill_rate"
                ]
                -
                n[
                    "same_period_fill_rate"
                ]
            ),

        "backlog_change_pct":

            100.0
            *
            (
                r[
                    "mean_customer_backlog"
                ]
                /
                n[
                    "mean_customer_backlog"
                ]
                -
                1.0
            ),

        "rejected_units_change":

            r[
                "arrival_rejected_units"
            ]

            -

            n[
                "arrival_rejected_units"
            ],

    })


c1 = pd.DataFrame(
    rows
)


c1[
    "scenario"
] = pd.Categorical(

    c1[
        "scenario"
    ],

    SCENARIO_ORDER,

    ordered=True,

)


c1[
    "method"
] = pd.Categorical(

    c1[
        "method"
    ],

    METHOD_ORDER,

    ordered=True,

)


c1 = (

    c1

    .sort_values(
        [
            "scenario",
            "method",
        ]
    )

    .reset_index(
        drop=True
    )

)


c1_formatted = pd.DataFrame({

    "Scenario":
        c1[
            "scenario"
        ].astype(str),

    "Method":
        c1[
            "method"
        ].astype(str),

    "Cost change (%)":
        c1[
            "cost_change_pct"
        ].map(
            lambda x:
            f"{x:.2f}"
        ),

    "Eventual FR change (pp)":
        c1[
            "eventual_FR_change_pp"
        ].map(
            lambda x:
            f"{x:.2f}"
        ),

    "Immediate FR change (pp)":
        c1[
            "immediate_FR_change_pp"
        ].map(
            lambda x:
            f"{x:.2f}"
        ),

    "Backlog change (%)":
        c1[
            "backlog_change_pct"
        ].map(
            lambda x:
            f"{x:.2f}"
        ),

    "Rejected units change":
        c1[
            "rejected_units_change"
        ].map(
            lambda x:
            f"{x:.2f}"
        ),

})


save_table(

    c1,

    c1_formatted,

    "TableC1_OOD_Degradation",

)


# ============================================================
# 14. TABLE C2
# Corrected OOD safety diagnostics
# ============================================================

c2 = (

    ood

    .groupby(
        [
            "scenario",
            "method",
        ],
        as_index=False,
    )

    .agg(

        meaningful_rejection_pct=
            (
                "arrival_rejected_units",

                lambda x:
                100.0
                *
                (
                    x > EPS_RHO
                ).mean(),

            ),

        mean_rejected_units=
            (
                "arrival_rejected_units",
                "mean",
            ),

        mean_attempted_infeasibility_steps=
            (
                "attempted_capacity_violations",
                "mean",
            ),

        actual_overflow_episodes_pct=
            (
                "actual_capacity_violations",

                lambda x:
                100.0
                *
                (
                    x > 0
                ).mean(),

            ),

    )

)


c2[
    "scenario"
] = pd.Categorical(

    c2[
        "scenario"
    ],

    SCENARIO_ORDER,

    ordered=True,

)


c2[
    "method"
] = pd.Categorical(

    c2[
        "method"
    ],

    METHOD_ORDER,

    ordered=True,

)


c2 = (

    c2

    .sort_values(
        [
            "scenario",
            "method",
        ]
    )

    .reset_index(
        drop=True
    )

)


c2_formatted = pd.DataFrame({

    "Scenario":
        c2[
            "scenario"
        ].astype(str),

    "Method":
        c2[
            "method"
        ].astype(str),

    "Meaningful rejection episodes (%)":
        c2[
            "meaningful_rejection_pct"
        ].map(
            lambda x:
            f"{x:.1f}"
        ),

    "Mean rejected units":
        c2[
            "mean_rejected_units"
        ].map(
            fmt_rejected
        ),

    "Mean attempted infeasibility steps":
        c2[
            "mean_attempted_infeasibility_steps"
        ].map(
            lambda x:
            f"{x:.2f}"
        ),

    "Actual overflow episodes (%)":
        c2[
            "actual_overflow_episodes_pct"
        ].map(
            lambda x:
            f"{x:.1f}"
        ),

})


save_table(

    c2,

    c2_formatted,

    "TableC2_OOD_Safety",

)


# ============================================================
# 15. FIGURE 3
# Objective-cost distribution
# ============================================================

fig, ax = plt.subplots(
    figsize=(10.5, 6.2)
)


box_data = [

    nom_s.loc[

        nom_s[
            "method"
        ]
        == method,

        "objective_cost",

    ].to_numpy()

    for method in METHOD_ORDER

]


box_kwargs = dict(

    showmeans=True,

    meanprops={

        "marker":
            "^",

        "markerfacecolor":
            "black",

        "markeredgecolor":
            "black",

        "markersize":
            5,

    },

)


try:

    ax.boxplot(

        box_data,

        tick_labels=[
            PLOT_LABEL[m]
            for m in METHOD_ORDER
        ],

        **box_kwargs,

    )

except TypeError:

    ax.boxplot(

        box_data,

        labels=[
            PLOT_LABEL[m]
            for m in METHOD_ORDER
        ],

        **box_kwargs,

    )


ax.set_yscale(
    "log"
)

ax.set_ylabel(
    "Objective cost"
)

ax.tick_params(
    axis="x",
    rotation=22,
)

ax.grid(
    axis="y",
    alpha=0.25,
)

fig.tight_layout()


save_figure(

    fig,

    "Fig3_Objective_Cost",

)


# ============================================================
# 16. FIGURE 4
# Eventual and immediate fill rates
# ============================================================

x = np.arange(
    len(
        METHOD_ORDER
    )
)

width = 0.38


eventual_mean = []
eventual_ci = []

immediate_mean = []
immediate_ci = []


for method in METHOD_ORDER:

    d = nom_s[
        nom_s[
            "method"
        ]
        == method
    ]


    eventual_mean.append(

        d[
            "fill_rate"
        ].mean()

    )

    eventual_ci.append(

        ci95(
            d[
                "fill_rate"
            ]
        )

    )


    immediate_mean.append(

        d[
            "same_period_fill_rate"
        ].mean()

    )

    immediate_ci.append(

        ci95(
            d[
                "same_period_fill_rate"
            ]
        )

    )


fig, ax = plt.subplots(
    figsize=(10.5, 6)
)


ax.bar(

    x - width / 2,

    eventual_mean,

    width,

    yerr=
        eventual_ci,

    capsize=3,

    label=
        "Eventual FR",

)


ax.bar(

    x + width / 2,

    immediate_mean,

    width,

    yerr=
        immediate_ci,

    capsize=3,

    label=
        "Immediate FR",

)


ax.set_ylabel(
    "Fill rate"
)

ax.set_ylim(
    0,
    1.05,
)

ax.set_xticks(
    x
)

ax.set_xticklabels(

    [
        PLOT_LABEL[m]
        for m in METHOD_ORDER
    ],

    rotation=22,

    ha="right",

)

ax.grid(
    axis="y",
    alpha=0.25,
)

ax.legend(
    frameon=False
)

fig.tight_layout()


save_figure(

    fig,

    "Fig4_Service",

)


# ============================================================
# 17. FIGURE 5
# Inventory–backlog operating points
# ============================================================

markers = [
    "o",
    "s",
    "^",
    "D",
    "v",
    "P",
    "X",
]


fig, ax = plt.subplots(
    figsize=(9.2, 6.2)
)


for method, marker in zip(
    METHOD_ORDER,
    markers,
):

    d = nom_s[
        nom_s[
            "method"
        ]
        == method
    ]


    inventory = (
        d[
            "mean_inventory"
        ]
    )

    backlog = (
        d[
            "mean_customer_backlog"
        ]
    )


    ax.errorbar(

        inventory.mean(),

        backlog.mean(),

        xerr=
            ci95(
                inventory
            ),

        yerr=
            ci95(
                backlog
            ),

        fmt=
            marker,

        markersize=
            7,

        capsize=
            3,

        label=
            PLOT_LABEL[
                method
            ],

    )


ax.set_xlabel(
    "Mean inventory"
)

ax.set_ylabel(
    "Mean customer backlog"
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

fig.tight_layout()


save_figure(

    fig,

    "Fig5_Inventory_Backlog",

)


# ============================================================
# 18. FIGURE 6
# Echelon-specific bullwhip
# ============================================================

bullwhip_columns = [

    "bullwhip_echelon_0",

    "bullwhip_echelon_1",

    "bullwhip_echelon_2",

]


bullwhip_labels = [

    "Echelon 1",

    "Echelon 2",

    "Echelon 3",

]


x = np.arange(
    len(
        METHOD_ORDER
    )
)

width = 0.24


fig, ax = plt.subplots(
    figsize=(11, 6.2)
)


for j, (
    column,
    label,
) in enumerate(
    zip(
        bullwhip_columns,
        bullwhip_labels,
    )
):

    means = []
    cis = []


    for method in METHOD_ORDER:

        d = nom_s.loc[

            nom_s[
                "method"
            ]
            == method,

            column,

        ]


        means.append(
            d.mean()
        )

        cis.append(
            ci95(
                d
            )
        )


    ax.bar(

        x
        +
        (
            j - 1
        )
        *
        width,

        means,

        width,

        yerr=
            cis,

        capsize=
            2,

        label=
            label,

    )


ax.set_yscale(
    "log"
)

ax.set_ylabel(
    "Bullwhip ratio"
)

ax.set_xticks(
    x
)

ax.set_xticklabels(

    [
        PLOT_LABEL[m]
        for m in METHOD_ORDER
    ],

    rotation=22,

    ha="right",

)

ax.grid(
    axis="y",
    alpha=0.25,
)

ax.legend(

    frameon=False,

    ncol=3,

)

fig.tight_layout()


save_figure(

    fig,

    "Fig6_Bullwhip",

)


# ============================================================
# 19. FIGURE 9
# OOD objective cost
# ============================================================

fig, ax = plt.subplots(
    figsize=(9.8, 6)
)


for method, marker in zip(
    METHOD_ORDER,
    markers,
):

    means = []
    cis = []


    for scenario in SCENARIO_ORDER:

        d = ood_s.loc[

            (
                ood_s[
                    "scenario"
                ]
                ==
                scenario
            )

            &

            (
                ood_s[
                    "method"
                ]
                ==
                method
            ),

            "objective_cost",

        ]


        means.append(
            d.mean()
        )

        cis.append(
            ci95(
                d
            )
        )


    ax.errorbar(

        SCENARIO_ORDER,

        means,

        yerr=
            cis,

        marker=
            marker,

        linewidth=
            1.4,

        capsize=
            3,

        label=
            PLOT_LABEL[
                method
            ],

    )


ax.set_yscale(
    "log"
)

ax.set_ylabel(
    "Objective cost"
)

ax.set_xlabel(
    "OOD scenario"
)

ax.tick_params(
    axis="x",
    rotation=15,
)

ax.grid(
    alpha=0.25
)

ax.legend(

    frameon=False,

    ncol=2,

)

fig.tight_layout()


save_figure(

    fig,

    "Fig9_OOD_Objective_Cost",

)


# ============================================================
# 20. FIGURE 10
# OOD eventual and immediate service
# ============================================================

fig, axes = plt.subplots(

    1,

    2,

    figsize=(12.5, 5.4),

    sharey=True,

)


for method, marker in zip(
    METHOD_ORDER,
    markers,
):

    eventual = []
    eventual_ci = []

    immediate = []
    immediate_ci = []


    for scenario in SCENARIO_ORDER:

        d = ood_s[

            (
                ood_s[
                    "scenario"
                ]
                ==
                scenario
            )

            &

            (
                ood_s[
                    "method"
                ]
                ==
                method
            )

        ]


        eventual.append(

            d[
                "fill_rate"
            ].mean()

        )

        eventual_ci.append(

            ci95(
                d[
                    "fill_rate"
                ]
            )

        )


        immediate.append(

            d[
                "same_period_fill_rate"
            ].mean()

        )

        immediate_ci.append(

            ci95(
                d[
                    "same_period_fill_rate"
                ]
            )

        )


    axes[
        0
    ].errorbar(

        SCENARIO_ORDER,

        eventual,

        yerr=
            eventual_ci,

        marker=
            marker,

        linewidth=
            1.3,

        capsize=
            3,

        label=
            PLOT_LABEL[
                method
            ],

    )


    axes[
        1
    ].errorbar(

        SCENARIO_ORDER,

        immediate,

        yerr=
            immediate_ci,

        marker=
            marker,

        linewidth=
            1.3,

        capsize=
            3,

        label=
            PLOT_LABEL[
                method
            ],

    )


axes[
    0
].set_title(
    "(a) Eventual fill rate"
)

axes[
    1
].set_title(
    "(b) Immediate fill rate"
)

axes[
    0
].set_ylabel(
    "Fill rate"
)


for ax in axes:

    ax.set_ylim(
        0,
        1.03,
    )

    ax.grid(
        alpha=0.25
    )

    ax.tick_params(
        axis="x",
        rotation=18,
    )


axes[
    1
].legend(

    frameon=False,

    fontsize=8,

)

fig.tight_layout()


save_figure(

    fig,

    "Fig10_OOD_Service",

)


# ============================================================
# 21. FIGURE 11
# Corrected cost sensitivity
# ============================================================

fig, ax = plt.subplots(
    figsize=(9.5, 6)
)


for method, marker in zip(
    METHOD_ORDER,
    markers,
):

    row = t9[
        t9[
            "method"
        ].astype(str)
        ==
        method
    ].iloc[
        0
    ]


    y = [

        row[
            "mult_0.5"
        ],

        row[
            "mult_1.0"
        ],

        row[
            "mult_2.0"
        ],

    ]


    ax.plot(

        MULTIPLIERS,

        y,

        marker=
            marker,

        linewidth=
            1.4,

        label=
            PLOT_LABEL[
                method
            ],

    )


ax.set_yscale(
    "log"
)

ax.set_xlabel(
    "Backlog-cost multiplier"
)

ax.set_ylabel(
    "Recomputed economic cost"
)

ax.set_xticks(
    MULTIPLIERS
)

ax.grid(
    alpha=0.25
)

ax.legend(

    frameon=False,

    ncol=2,

)

fig.tight_layout()


save_figure(

    fig,

    "Fig11_Cost_Sensitivity",

)


# ============================================================
# 22. EXCEL WORKBOOK
# ============================================================

excel_file = (

    TABLE_DIR
    /
    "Manuscript_Tables.xlsx"

)


with pd.ExcelWriter(

    excel_file,

    engine="openpyxl",

) as writer:


    t4_formatted.to_excel(

        writer,

        sheet_name="Table5",

        index=False,

    )


    t5_formatted.to_excel(

        writer,

        sheet_name="Table6",

        index=False,

    )


    t6_formatted.to_excel(

        writer,

        sheet_name="Table7",

        index=False,

    )


    t8_formatted.to_excel(

        writer,

        sheet_name="Table9",

        index=False,

    )


    t9_formatted.to_excel(

        writer,

        sheet_name="Table10",

        index=False,

    )


    c1_formatted.to_excel(

        writer,

        sheet_name="TableC1",

        index=False,

    )


    c2_formatted.to_excel(

        writer,

        sheet_name="TableC2",

        index=False,

    )


print(
    "Saved Excel workbook:",
    excel_file
)


# ============================================================
# 23. FINAL CHECKS
# ============================================================

print("\n")
print("=" * 90)
print(
    "MANUSCRIPT OUTPUTS COMPLETE"
)
print("=" * 90)


print(
    "\nTABLE 5"
)

print(
    t4_formatted.to_string(
        index=False
    )
)


print(
    "\nTABLE 7"
)

print(
    t6_formatted.to_string(
        index=False
    )
)


print(
    "\nTABLE 9"
)

print(
    t8_formatted.to_string(
        index=False
    )
)


print(
    "\nTABLE 10"
)

print(
    t9_formatted.to_string(
        index=False
    )
)


print(
    "\nPROJECTION AUDIT"
)

print(

    nom

    .groupby(
        "method"
    )[
        [
            "projection_intervention_steps",
            "projection_l1_units",
        ]
    ]

    .mean()

    .reindex(
        METHOD_ORDER
    )

    .to_string()

)


print("\n")
print(
    "OUTPUT DIRECTORY:"
)

print(
    OUTDIR.resolve()
)