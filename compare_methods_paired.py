from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

from inventory_rl.demand import build_demand_process
from inventory_rl.env import MultiEchelonInventoryEnv
from inventory_rl.models import ActorCritic
from inventory_rl.utils import set_seed, ensure_dir
from inventory_rl.baselines import RandomPolicy, OrderUpToPolicy, DemandSmoothingPolicy, SSPolicy


def parse_args():
    p = argparse.ArgumentParser(description="Paired comparison with CRN, (s,S), backlog metrics, and stats.")
    p.add_argument("--config", type=str, default="config_nominal.yaml")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--outdir", type=str, default=None)
    p.add_argument("--run_random", action="store_true")
    return p.parse_args()


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_mean_ci(x, alpha=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(x))
    if len(x) < 2 or np.allclose(x, x[0], rtol=1e-12, atol=1e-12):
        return mean, mean, mean
    sem = stats.sem(x, nan_policy="omit")
    if not np.isfinite(sem) or sem == 0:
        return mean, mean, mean
    lo, hi = stats.t.interval(alpha, df=len(x) - 1, loc=mean, scale=sem)
    if not np.isfinite(lo) or not np.isfinite(hi):
        return mean, mean, mean
    return mean, float(lo), float(hi)


def cohens_d(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.sqrt(((len(a)-1)*np.var(a, ddof=1) + (len(b)-1)*np.var(b, ddof=1)) / (len(a)+len(b)-2))
    return np.nan if pooled <= 1e-12 else float((np.mean(a) - np.mean(b)) / pooled)


def paired_cohens_d(diff):
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2 or np.std(diff, ddof=1) <= 1e-12:
        return np.nan
    return float(np.mean(diff) / np.std(diff, ddof=1))


def cliffs_delta(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    gt = 0; lt = 0
    for x in a:
        gt += np.sum(x > b)
        lt += np.sum(x < b)
    return float((gt - lt) / (len(a) * len(b)))


def generate_common_traces(env_cfg: dict, episodes: int, base_seed: int) -> List[dict]:
    """Generate exogenous demand and lead-time streams shared by all policies in paired evaluation."""
    T = int(env_cfg["episode_length"])
    N = int(env_cfg["num_echelons"])
    lt_min = int(env_cfg["lead_time_min"])
    lt_max = int(env_cfg["lead_time_max"])
    traces = []
    for ep in range(1, episodes + 1):
        dp = build_demand_process(env_cfg["demand"], seed=base_seed + 10000 + ep)
        demand_trace = [max(0.0, float(np.round(dp.sample()))) for _ in range(T)]
        rng = np.random.default_rng(base_seed + 20000 + ep)
        # oversupply lead-time stream; if exhausted env falls back to lt_max
        lead_time_trace = rng.integers(lt_min, lt_max + 1, size=T * (N + 4) * 3).astype(int).tolist()
        traces.append({"episode": ep, "demand": demand_trace, "lead_times": lead_time_trace})
    return traces


def build_model(cfg: dict, env: MultiEchelonInventoryEnv, checkpoint: str):
    device = str(cfg["train"].get("device", "cpu"))
    ckpt = torch.load(checkpoint, map_location=device)
    model = ActorCritic(
        obs_dim=env.obs_dim,
        action_dim=env.N,
        num_nodes=env.N,
        node_feat_dim=env.node_feat_dim,
        actor_hidden=int(cfg["model"]["actor_hidden"]),
        critic_hidden=int(cfg["model"]["critic_hidden"]),
        use_transformer=bool(cfg["model"].get("use_transformer", False)),
        transformer_d_model=int(cfg["model"].get("transformer_d_model", 64)),
        transformer_nhead=int(cfg["model"].get("transformer_nhead", 4)),
        transformer_layers=int(cfg["model"].get("transformer_layers", 2)),
        gnn_hidden=int(cfg["model"].get("gnn_hidden", 64)),
        history_len=env.history_len,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, device, ckpt


def greedy_action(model, obs: dict, max_order: float, device: str) -> np.ndarray:
    flat = torch.tensor(obs["flat"], dtype=torch.float32, device=device).unsqueeze(0)
    hist = torch.tensor(obs["customer_demand_hist"], dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        dist = model.action_dist(flat, hist)
        action = dist.mean * max_order
    return action.squeeze(0).detach().cpu().numpy()


def build_baselines(cfg: dict, env: MultiEchelonInventoryEnv) -> Dict[str, object]:
    bcfg = cfg.get("baselines", {})
    policies = {
        "order_up_to": OrderUpToPolicy(
            targets=bcfg.get("order_up_to_targets", [80, 120, 160]),
            max_order=env.max_order,
        ),
        "demand_smoothing": DemandSmoothingPolicy(
            num_echelons=env.N,
            max_order=env.max_order,
            cover_periods=bcfg.get("cover_periods", [2.0, 2.5, 3.0]),
            safety_stock=bcfg.get("safety_stock", [20.0, 30.0, 40.0]),
            demand_smoothing_alpha=float(bcfg.get("demand_smoothing_alpha", 0.30)),
            init_forecast=float(bcfg.get("init_forecast", 10.0)),
        ),
        "sS_policy": SSPolicy(
            s_levels=bcfg.get("ss_s_levels", [40, 70, 100]),
            S_levels=bcfg.get("ss_S_levels", [100, 160, 220]),
            max_order=env.max_order,
        ),
    }
    return policies


def summarize_episode(method: str, ep: int, summary: dict, demand_sum: float, served_sum: float, env: MultiEchelonInventoryEnv) -> dict:
    row = {
        "method": method,
        "episode": int(ep),
        "episode_reward": float(summary.get("episode_reward", np.nan)),
        "holding_cost": float(summary.get("holding_cost", np.nan)),
        "ordering_cost": float(summary.get("ordering_cost", np.nan)),
        "stockout_cost": float(summary.get("stockout_cost", np.nan)),
        "smoothness_cost": float(summary.get("smoothness_cost", np.nan)),
        "fill_rate": float(summary.get("fill_rate", np.nan)),
        "same_period_fill_rate": float(summary.get("same_period_fill_rate", 1.0 if demand_sum <= 1e-12 else served_sum / demand_sum)),
        "capacity_violations": int(summary.get("capacity_violations", 0)),
        "actual_capacity_violations": int(summary.get("actual_capacity_violations", summary.get("capacity_violations", 0))),
        "arrival_rejected_units": float(summary.get("arrival_rejected_units", 0.0)),
        "arrival_rejection_events": int(summary.get("arrival_rejection_events", 0)),
        "attempted_capacity_violations": int(summary.get("attempted_capacity_violations", 0)),
        "mean_inventory": float(summary.get("mean_inventory", np.nan)),
        "mean_customer_backlog": float(summary.get("mean_customer_backlog", np.nan)),
        "mean_system_backlog": float(summary.get("mean_system_backlog", np.nan)),
        "backlog_incidence_rate": float(summary.get("backlog_incidence_rate", np.nan)),
        "ending_customer_backlog": float(summary.get("ending_customer_backlog", np.nan)),
        "total_demand": float(summary.get("total_demand", demand_sum)),
        "total_served": float(summary.get("total_served", served_sum)),
    }
    for i in range(env.N):
        row[f"bullwhip_echelon_{i}"] = float(summary.get(f"bullwhip_echelon_{i}", np.nan))
    return row


def run_one_method(cfg: dict, method: str, traces: list, policy=None, model=None, device="cpu", checkpoint_service_penalty=None):
    env = MultiEchelonInventoryEnv(cfg["env"], seed=int(cfg["seed"]))
    if checkpoint_service_penalty is not None:
        env.service_penalty = float(checkpoint_service_penalty)
    episode_rows = []
    step_rows = []
    for tr in traces:
        ep = int(tr["episode"])
        env.set_exogenous_trace(tr["demand"], tr["lead_times"])
        obs, _ = env.reset(seed=int(cfg["seed"]) + ep)
        if policy is not None and hasattr(policy, "reset"):
            policy.reset()
        done = False
        step = 0
        demand_sum = 0.0
        served_sum = 0.0
        last_info = {}
        while not done:
            if method == "safe_rl":
                action = greedy_action(model, obs, env.max_order, device)
            else:
                action = policy.act(env.export_state())
            obs, reward, done, info = env.step(action)
            step += 1
            demand_sum += float(info.get("demand_step", 0.0))
            served_sum += float(info.get("served_step", 0.0))
            last_info = info
            step_rows.append({
                "method": method, "episode": ep, "step": step,
                "reward": float(reward),
                "holding_cost": float(info.get("holding_cost", np.nan)),
                "ordering_cost": float(info.get("ordering_cost", np.nan)),
                "stockout_cost": float(info.get("stockout_cost", np.nan)),
                "smoothness_cost": float(info.get("smoothness_cost", np.nan)),
                "demand_step": float(info.get("demand_step", np.nan)),
                "served_step": float(info.get("served_step", np.nan)),
                "fill_rate_step": float(info.get("fill_rate_step", np.nan)),
                "customer_backlog_step": float(info.get("customer_backlog_step", np.nan)),
                "system_backlog_step": float(info.get("system_backlog_step", np.nan)),
                "capacity_violations_step": int(info.get("capacity_violations_step", 0)),
                "actual_capacity_violations_step": int(info.get("actual_capacity_violations_step", info.get("capacity_violations_step", 0))),
                "actual_capacity_overflow_units_step": float(info.get("actual_capacity_overflow_units_step", 0.0)),
                "arrival_rejected_units_step": float(info.get("arrival_rejected_units_step", 0.0)),
                "arrival_rejection_events_step": int(info.get("arrival_rejection_events_step", 0)),
                "attempted_capacity_violations_step": int(info.get("attempted_capacity_violations_step", 0)),
                "attempted_capacity_excess_units_step": float(info.get("attempted_capacity_excess_units_step", 0.0)),
                "max_inventory_minus_capacity_step": float(info.get("max_inventory_minus_capacity_step", np.nan)),
            })
        episode_rows.append(summarize_episode(method, ep, last_info.get("episode_summary", {}), demand_sum, served_sum, env))
    return pd.DataFrame(episode_rows), pd.DataFrame(step_rows)


def make_summary_table(results: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "episode_reward", "holding_cost", "ordering_cost", "stockout_cost", "smoothness_cost",
        "fill_rate", "same_period_fill_rate", "capacity_violations", "actual_capacity_violations",
        "arrival_rejected_units", "arrival_rejection_events", "attempted_capacity_violations", "mean_inventory",
        "mean_customer_backlog", "mean_system_backlog", "backlog_incidence_rate", "ending_customer_backlog",
        "bullwhip_echelon_0", "bullwhip_echelon_1", "bullwhip_echelon_2",
    ]
    rows = []
    for method, g in results.groupby("method"):
        row = {"method": method, "episodes": len(g)}
        for m in metrics:
            if m in g.columns:
                mean, lo, hi = safe_mean_ci(g[m].values)
                row[f"{m}_mean"] = mean
                row[f"{m}_ci_low"] = lo
                row[f"{m}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_tests(results: pd.DataFrame, ref="safe_rl") -> pd.DataFrame:
    metrics = [
        "episode_reward", "stockout_cost", "fill_rate", "same_period_fill_rate", "capacity_violations",
        "actual_capacity_violations", "arrival_rejected_units", "attempted_capacity_violations",
        "mean_customer_backlog", "backlog_incidence_rate", "bullwhip_echelon_2"
    ]
    rows = []
    methods = [m for m in results["method"].unique() if m != ref]
    ref_df = results[results["method"] == ref].set_index("episode")
    for other in methods:
        oth_df = results[results["method"] == other].set_index("episode")
        common_eps = sorted(set(ref_df.index).intersection(set(oth_df.index)))
        for metric in metrics:
            if metric not in ref_df.columns or metric not in oth_df.columns:
                continue
            a = ref_df.loc[common_eps, metric].astype(float).values
            b = oth_df.loc[common_eps, metric].astype(float).values
            mask = np.isfinite(a) & np.isfinite(b)
            a = a[mask]; b = b[mask]
            if len(a) < 2:
                continue
            diff = a - b
            try:
                paired_t_p = float(stats.ttest_rel(a, b, nan_policy="omit").pvalue)
            except Exception:
                paired_t_p = np.nan
            try:
                wilcoxon_p = float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
            except Exception:
                wilcoxon_p = np.nan
            rows.append({
                "comparison": f"{ref}_vs_{other}",
                "metric": metric,
                "n_paired_episodes": int(len(a)),
                "safe_rl_mean": float(np.mean(a)),
                "other_mean": float(np.mean(b)),
                "mean_difference_safe_minus_other": float(np.mean(diff)),
                "paired_t_p": paired_t_p,
                "wilcoxon_p": wilcoxon_p,
                "paired_cohens_d": paired_cohens_d(diff),
                "unpaired_cohens_d": cohens_d(a, b),
                "cliffs_delta": cliffs_delta(a, b),
            })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    cfg = load_cfg(args.config)
    set_seed(int(cfg["seed"]))
    episodes = int(args.episodes or cfg.get("evaluation", {}).get("episodes", cfg.get("eval", {}).get("episodes", 50)))
    out_dir = Path(args.outdir) if args.outdir else Path("outputs") / f"{cfg['experiment_name']}_paired_comparison"
    ensure_dir(out_dir)

    traces = generate_common_traces(cfg["env"], episodes, int(cfg["seed"]))
    env_template = MultiEchelonInventoryEnv(cfg["env"], seed=int(cfg["seed"]))
    model, device, ckpt = build_model(cfg, env_template, args.checkpoint)

    all_ep = []
    all_step = []
    ep_df, step_df = run_one_method(
        cfg, "safe_rl", traces, model=model, device=device,
        checkpoint_service_penalty=ckpt.get("service_penalty", None)
    )
    all_ep.append(ep_df); all_step.append(step_df)

    policies = build_baselines(cfg, env_template)
    if args.run_random:
        policies["random"] = RandomPolicy(env_template.N, env_template.max_order, rng_seed=int(cfg["seed"]))

    for name, pol in policies.items():
        ep_df, step_df = run_one_method(cfg, name, traces, policy=pol)
        all_ep.append(ep_df); all_step.append(step_df)

    results = pd.concat(all_ep, ignore_index=True)
    step_results = pd.concat(all_step, ignore_index=True)
    summary = make_summary_table(results)
    tests = pairwise_tests(results, ref="safe_rl")

    results.to_csv(out_dir / "paired_episode_results.csv", index=False)
    step_results.to_csv(out_dir / "paired_step_results.csv", index=False)
    summary.to_csv(out_dir / "paired_summary_table.csv", index=False)
    tests.to_csv(out_dir / "paired_significance_tests.csv", index=False)

    print("Saved:", out_dir / "paired_episode_results.csv")
    print("Saved:", out_dir / "paired_step_results.csv")
    print("Saved:", out_dir / "paired_summary_table.csv")
    print("Saved:", out_dir / "paired_significance_tests.csv")
    print("\n=== Paired summary table ===")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 300)
    print(summary)


if __name__ == "__main__":
    main()
