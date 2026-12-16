from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class RegimeSwitchingDemand:
    regimes: list[dict]
    switch_prob: float
    rng: np.random.Generator

    def __post_init__(self) -> None:
        self.num_regimes = len(self.regimes)
        self.current_regime = 0

    def reset(self) -> None:
        self.current_regime = 0

    def sample(self) -> float:
        if self.rng.random() < self.switch_prob:
            self.current_regime = int(self.rng.integers(0, self.num_regimes))
        params = self.regimes[self.current_regime]
        value = self.rng.normal(float(params["mean"]), float(params["std"]))
        return float(max(0.0, value))


def build_demand_process(cfg: dict, seed: int) -> RegimeSwitchingDemand:
    rng = np.random.default_rng(seed)
    demand_type = cfg.get("type", "regime_switching")
    if demand_type != "regime_switching":
        raise ValueError(f"Unsupported demand type: {demand_type}")
    return RegimeSwitchingDemand(
        regimes=cfg["regimes"],
        switch_prob=float(cfg["switch_prob"]),
        rng=rng,
    )
