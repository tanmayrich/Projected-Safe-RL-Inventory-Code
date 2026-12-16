from __future__ import annotations

import numpy as np


class BaseInventoryPolicy:
    def reset(self) -> None:
        pass

    def act(self, state: dict) -> np.ndarray:
        raise NotImplementedError


class RandomPolicy(BaseInventoryPolicy):
    def __init__(self, num_echelons: int, max_order: float, rng_seed: int = 123):
        self.N = int(num_echelons)
        self.max_order = float(max_order)
        self.rng = np.random.default_rng(rng_seed)

    def reset(self) -> None:
        pass

    def act(self, state: dict) -> np.ndarray:
        return self.rng.uniform(0.0, self.max_order, size=self.N).astype(np.float32)


class OrderUpToPolicy(BaseInventoryPolicy):
    """Capacity-aware order-up-to / base-stock policy."""

    def __init__(self, targets, max_order: float):
        self.targets = np.asarray(targets, dtype=np.float32)
        self.N = len(self.targets)
        self.max_order = float(max_order)

    def reset(self) -> None:
        pass

    def act(self, state: dict) -> np.ndarray:
        inv = np.asarray(state["inventory"], dtype=np.float32)
        backlog = np.asarray(state["backlog"], dtype=np.float32)
        pipeline = np.asarray(state["pipeline"], dtype=np.float32)
        capacity = np.asarray(state["capacity"], dtype=np.float32)
        inventory_position = inv + pipeline - backlog
        raw_orders = np.maximum(0.0, self.targets - inventory_position)
        free_space = np.maximum(0.0, capacity - inv - pipeline)
        return np.clip(np.minimum(raw_orders, free_space), 0.0, self.max_order).astype(np.float32)


class SSPolicy(BaseInventoryPolicy):
    """
    Validation-tunable (s,S) baseline.

    For each echelon i:
      if inventory_position_i <= s_i: order up to S_i
      else: order 0

    This is a standard OR baseline and is more defensible than a single
    arbitrary order-up-to rule.
    """

    def __init__(self, s_levels, S_levels, max_order: float):
        self.s = np.asarray(s_levels, dtype=np.float32)
        self.S = np.asarray(S_levels, dtype=np.float32)
        if self.s.shape != self.S.shape:
            raise ValueError("s_levels and S_levels must have the same length")
        if np.any(self.S < self.s):
            raise ValueError("Each S level must be >= corresponding s level")
        self.N = len(self.s)
        self.max_order = float(max_order)

    def reset(self) -> None:
        pass

    def act(self, state: dict) -> np.ndarray:
        inv = np.asarray(state["inventory"], dtype=np.float32)
        backlog = np.asarray(state["backlog"], dtype=np.float32)
        pipeline = np.asarray(state["pipeline"], dtype=np.float32)
        capacity = np.asarray(state["capacity"], dtype=np.float32)
        inventory_position = inv + pipeline - backlog
        raw_orders = np.where(inventory_position <= self.s, np.maximum(0.0, self.S - inventory_position), 0.0)
        free_space = np.maximum(0.0, capacity - inv - pipeline)
        return np.clip(np.minimum(raw_orders, free_space), 0.0, self.max_order).astype(np.float32)


class DemandSmoothingPolicy(BaseInventoryPolicy):
    """
    Exponential-smoothing heuristic with cover-period and safety-stock targets.
    Upstream demand proxies are the downstream orders observed in the previous step.
    """

    def __init__(
        self,
        num_echelons: int,
        max_order: float,
        cover_periods,
        safety_stock,
        demand_smoothing_alpha: float = 0.30,
        init_forecast: float = 10.0,
    ):
        self.N = int(num_echelons)
        self.max_order = float(max_order)
        self.cover = np.asarray(cover_periods, dtype=np.float32)
        self.safety = np.asarray(safety_stock, dtype=np.float32)
        self.alpha = float(demand_smoothing_alpha)
        self.init_forecast = float(init_forecast)
        self.reset()

    def reset(self) -> None:
        self.forecast = np.full(self.N, self.init_forecast, dtype=np.float32)
        self.last_orders = np.zeros(self.N, dtype=np.float32)

    def act(self, state: dict) -> np.ndarray:
        inv = np.asarray(state["inventory"], dtype=np.float32)
        backlog = np.asarray(state["backlog"], dtype=np.float32)
        pipeline = np.asarray(state["pipeline"], dtype=np.float32)
        capacity = np.asarray(state["capacity"], dtype=np.float32)
        last_demand = float(state.get("last_demand", 0.0))
        observed = np.zeros(self.N, dtype=np.float32)
        observed[0] = last_demand
        for i in range(1, self.N):
            observed[i] = self.last_orders[i - 1]
        self.forecast = self.alpha * observed + (1.0 - self.alpha) * self.forecast
        target = self.cover * self.forecast + self.safety
        inventory_position = inv + pipeline - backlog
        raw_orders = np.maximum(0.0, target + backlog - inventory_position)
        free_space = np.maximum(0.0, capacity - inv - pipeline)
        orders = np.clip(np.minimum(raw_orders, free_space), 0.0, self.max_order).astype(np.float32)
        self.last_orders = orders.copy()
        return orders
