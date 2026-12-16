from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.baselines import SSPolicy
from compare_methods_paired import generate_common_traces, run_one_method


def parse_args():
    p = argparse.ArgumentParser(description="Validation tuning for (s,S) baseline using paired CRN traces.")
    p.add_argument("--config", type=str, default="config_nominal.yaml")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--outdir", type=str, default="outputs/baseline_tuning")
    p.add_argument("--service_target", type=float, default=None)
    return p.parse_args()


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_cfg(args.config)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    env = MultiEchelonInventoryEnv(cfg["env"], seed=int(cfg["seed"]))
    capacity = np.asarray(cfg["env"]["capacity"], dtype=float)
    target = float(args.service_target or cfg["env"].get("safety", {}).get("service_level_target", 0.95))

    # Candidate grid as fractions of capacity. This keeps the search compact and scale-aware.
    s_fracs = cfg.get("ss_tuning", {}).get("s_fracs", [0.10, 0.20, 0.30, 0.40])
    gap_fracs = cfg.get("ss_tuning", {}).get("gap_fracs", [0.15, 0.25, 0.35, 0.45])

    candidates = []
    for sf, gf in itertools.product(s_fracs, gap_fracs):
        s = np.maximum(0.0, np.round(capacity * float(sf), 2))
        S = np.minimum(capacity, np.round(s + capacity * float(gf), 2))
        if np.all(S >= s):
            candidates.append((s.tolist(), S.tolist(), sf, gf))

    traces = generate_common_traces(cfg["env"], int(args.episodes), int(cfg["seed"]) + 333000)
    rows = []
    all_eps = []

    for idx, (s_levels, S_levels, sf, gf) in enumerate(candidates, start=1):
        pol = SSPolicy(s_levels=s_levels, S_levels=S_levels, max_order=env.max_order)
        ep, _ = run_one_method(cfg, "sS_policy", traces, policy=pol)
        ep["candidate_id"] = idx
        ep["s_levels"] = str(s_levels)
        ep["S_levels"] = str(S_levels)
        all_eps.append(ep)
        rows.append({
            "candidate_id": idx,
            "s_frac": sf,
            "gap_frac": gf,
            "s_levels": str(s_levels),
            "S_levels": str(S_levels),
            "episode_reward_mean": float(ep["episode_reward"].mean()),
            "fill_rate_mean": float(ep["fill_rate"].mean()),
            "same_period_fill_rate_mean": float(ep["same_period_fill_rate"].mean()),
            "capacity_violations_mean": float(ep["capacity_violations"].mean()),
            "stockout_cost_mean": float(ep["stockout_cost"].mean()),
            "mean_inventory_mean": float(ep["mean_inventory"].mean()),
            "bullwhip_echelon_2_mean": float(ep.get("bullwhip_echelon_2", pd.Series([np.nan])).mean()),
        })

    summary = pd.DataFrame(rows)
    feasible = summary[summary["capacity_violations_mean"] <= 1e-9].copy()
    meets_service = feasible[feasible["fill_rate_mean"] >= target].copy()
    pool = meets_service if len(meets_service) else feasible
    if len(pool) == 0:
        pool = summary
    best = pool.sort_values(["episode_reward_mean", "fill_rate_mean"], ascending=[False, False]).iloc[0]

    summary.to_csv(out / "ss_tuning_summary.csv", index=False)
    pd.concat(all_eps, ignore_index=True).to_csv(out / "ss_tuning_episode_results.csv", index=False)

    best_yaml = {
        "baselines": {
            "ss_s_levels": yaml.safe_load(best["s_levels"]),
            "ss_S_levels": yaml.safe_load(best["S_levels"]),
        }
    }
    with open(out / "best_ss_baseline.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(best_yaml, f, sort_keys=False)

    print("Saved:", out / "ss_tuning_summary.csv")
    print("Saved:", out / "best_ss_baseline.yaml")
    print("Best (s,S):")
    print(best.to_string())


if __name__ == "__main__":
    main()
