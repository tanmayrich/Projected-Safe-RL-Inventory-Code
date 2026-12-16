from __future__ import annotations

import numpy as np

from inventory_rl.demand import build_demand_process


class MultiEchelonInventoryEnv:
    """
    Cooperative multi-echelon inventory environment.

    Node 0 = retailer (faces customer demand)
    Node N-1 = upstream supplier (orders from external infinite source)

    Action at each step: vector of order quantities for all echelons.
    order[i] = quantity ordered by node i from upstream node i+1
    order[N-1] = quantity ordered by upstream supplier from external source

    This version includes:
    - hard action projection for capacity safety
    - detailed per-step / per-episode cost logging
    - same-period and eventual fill-rate tracking
    - bullwhip metrics
    - ordering-cost regularization
    - order-smoothness regularization
    """

    def __init__(self, cfg: dict, seed: int = 123):
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.N = int(cfg["num_echelons"])
        self.num_echelons = self.N  # alias for downstream scripts
        self.T = int(cfg["episode_length"])
        self.max_order = float(cfg["max_order"])
        self.capacity = np.asarray(cfg["capacity"], dtype=np.float32)
        self.holding_cost = np.asarray(cfg["holding_cost"], dtype=np.float32)
        self.backlog_cost = np.asarray(cfg["backlog_cost"], dtype=np.float32)
        self.ordering_cost = np.asarray(cfg.get("ordering_cost", [0.0] * self.N), dtype=np.float32)

        self.lt_min = int(cfg["lead_time_min"])
        self.lt_max = int(cfg["lead_time_max"])
        self.history_len = int(cfg["history_len"])
        self.pipeline_len = int(cfg["pipeline_len"])
        self.initial_inventory = np.asarray(cfg["initial_inventory"], dtype=np.float32)
        self.enable_action_projection = bool(cfg.get("enable_action_projection", True))
        self.enable_detailed_eval = bool(cfg.get("enable_detailed_eval", True))

        safety = cfg.get("safety", {})
        self.service_level_target = float(safety.get("service_level_target", 0.95))
        self.service_penalty = float(safety.get("service_penalty_init", 5.0))
        self.service_penalty_lr = float(safety.get("service_penalty_lr", 0.05))
        self.capacity_penalty = float(safety.get("capacity_penalty", 100.0))
        # Numerical and physical capacity-handling settings.
        # actual_capacity_violations are counted only when post-state inventory exceeds capacity by this tolerance.
        self.capacity_tolerance = float(safety.get("capacity_tolerance", cfg.get("capacity_tolerance", 1e-5)))
        # Incoming shipments that arrive when a node is full are capacity-rejected rather than stored above capacity.
        # This preserves the hard storage-capacity invariant while still logging and penalizing rejected units.
        self.penalize_rejected_arrivals = bool(safety.get("penalize_rejected_arrivals", cfg.get("penalize_rejected_arrivals", True)))

        smooth_cfg = cfg.get("smoothness", {})
        self.smoothness_penalty = float(smooth_cfg.get("penalty", 0.0))
        self.smoothness_type = str(smooth_cfg.get("type", "l1")).lower()

        self.demand_process = build_demand_process(cfg["demand"], seed=seed)

        # Optional externally supplied common-random-number traces for paired evaluation.
        # If not set, the environment behaves exactly as before.
        self._external_demand_trace = None
        self._external_lead_time_trace = None

        # PAIRED_LEAD_TIME_MATRIX
        # Optional [period, receiving-echelon] matrix used for
        # truly paired lead-time evaluation across policies.
        self._external_lead_time_matrix = None

        self._demand_trace_idx = 0
        self._lead_trace_idx = 0

        self.reset(seed=seed)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
            self.demand_process = build_demand_process(self.cfg["demand"], seed=seed)

        self.t = 0
        self.inv = self.initial_inventory.copy().astype(np.float32)
        self.inventory = self.inv  # alias for external scripts
        self.backlog = np.zeros(self.N, dtype=np.float32)

        # shipments arriving to node i: list[(qty, arrival_time)]
        self.transit = [[] for _ in range(self.N)]
        self.pipeline = self.transit  # alias for external scripts

        self.order_hist = np.zeros((self.N, self.history_len), dtype=np.float32)
        self.customer_demand_hist = np.zeros(self.history_len, dtype=np.float32)
        self.prev_action = np.zeros(self.N, dtype=np.float32)

        # Reset trace pointers but keep the externally supplied trace object if present.
        self._demand_trace_idx = 0
        self._lead_trace_idx = 0

        # aggregate episode tracking
        self.total_demand = 0.0
        self.total_served_any = 0.0
        self.total_served_same_period = 0.0
        self.capacity_violations = 0
        self.total_reward = 0.0
        self.last_demand_value = 0.0

        self._reset_episode_logs()
        return self._get_obs(), self._get_info(done=False)

    def _reset_episode_logs(self):
        self._ep_holding_cost = 0.0
        self._ep_ordering_cost = 0.0
        self._ep_stockout_cost = 0.0
        self._ep_smoothness_cost = 0.0
        self._ep_reward = 0.0
        self._ep_capacity_violations = 0
        self._ep_arrival_rejected_units = 0.0
        self._ep_arrival_rejection_events = 0
        self._ep_attempted_capacity_violations = 0
        self._ep_total_demand = 0.0
        self._ep_total_served = 0.0
        self._ep_total_served_same_period = 0.0
        self._ep_customer_backlog_sum = 0.0
        self._ep_system_backlog_sum = 0.0
        self._ep_customer_backlog_periods = 0
        self._ep_demand_series = []
        self._ep_inventory_series = [[] for _ in range(self.num_echelons)]
        self._ep_order_series = [[] for _ in range(self.num_echelons)]
        self._ep_backlog_series = [[] for _ in range(self.num_echelons)]

    def _bullwhip_ratio(self, orders, demand):
        orders = np.asarray(orders, dtype=float)
        demand = np.asarray(demand, dtype=float)
        if len(orders) < 2 or len(demand) < 2:
            return np.nan
        dv = np.var(demand, ddof=1)
        if dv < 1e-12:
            return np.nan
        return float(np.var(orders, ddof=1) / dv)

    def _pipeline_totals(self):
        totals = []
        for p in self.transit:
            if isinstance(p, (list, tuple)):
                totals.append(float(np.sum([qty for qty, _ in p])) if len(p) > 0 else 0.0)
            else:
                totals.append(float(np.sum(np.asarray(p, dtype=float))))
        return np.asarray(totals, dtype=float)

    def set_exogenous_trace(self, demand_trace=None, lead_time_trace=None):
        """
        Supply pre-generated stochastic traces for paired/common-random-number evaluation.

        demand_trace:
            Sequence with one customer-demand value per period.

        lead_time_trace:
            Either:
            1. legacy 1-D sequence consumed when shipments are created, or
            2. a 2-D array of shape [episode_length, num_echelons].

        The 2-D form is preferred for paired evaluation because
        lead time is then indexed by period and receiving echelon,
        independent of the policy's shipment frequency.
        """
        self._external_demand_trace = (
            None if demand_trace is None else list(demand_trace)
        )

        self._external_lead_time_trace = None
        self._external_lead_time_matrix = None

        if lead_time_trace is not None:

            arr = np.asarray(lead_time_trace)

            if arr.ndim == 2:

                if arr.shape[1] != self.N:
                    raise ValueError(
                        f"lead_time matrix must have {self.N} columns, "
                        f"received shape {arr.shape}"
                    )

                self._external_lead_time_matrix = arr.astype(int)

            else:

                self._external_lead_time_trace = list(lead_time_trace)

        self._demand_trace_idx = 0
        self._lead_trace_idx = 0


    def clear_exogenous_trace(self):
        self._external_demand_trace = None
        self._external_lead_time_trace = None
        self._external_lead_time_matrix = None
        self._demand_trace_idx = 0
        self._lead_trace_idx = 0

    def _sample_customer_demand(self) -> float:
        if self._external_demand_trace is not None:
            if self._demand_trace_idx >= len(self._external_demand_trace):
                raise IndexError("Demand trace exhausted. Provide at least episode_length demand values.")
            d = float(self._external_demand_trace[self._demand_trace_idx])
            self._demand_trace_idx += 1
            return max(0.0, float(np.round(d)))
        return max(0.0, float(np.round(self.demand_process.sample())))

    def _sample_lead_time(self, echelon_idx=None) -> int:
        """
        Sample replenishment lead time.

        During final paired evaluation, if a [T,N] external lead-time
        matrix is supplied, the value is indexed by current period
        and receiving echelon. This ensures every policy faces exactly
        the same exogenous lead time for the same period/echelon.
        """

        if (
            self._external_lead_time_matrix is not None
            and echelon_idx is not None
        ):

            row = int(
                np.clip(
                    self.t - 1,
                    0,
                    self._external_lead_time_matrix.shape[0] - 1,
                )
            )

            col = int(
                np.clip(
                    echelon_idx,
                    0,
                    self.N - 1,
                )
            )

            lt = int(
                self._external_lead_time_matrix[row, col]
            )

            return int(
                np.clip(
                    lt,
                    self.lt_min,
                    self.lt_max,
                )
            )


        # Legacy paired stream
        if self._external_lead_time_trace is not None:

            if self._lead_trace_idx >= len(
                self._external_lead_time_trace
            ):
                return int(self.lt_max)

            lt = int(
                self._external_lead_time_trace[
                    self._lead_trace_idx
                ]
            )

            self._lead_trace_idx += 1

            return int(
                np.clip(
                    lt,
                    self.lt_min,
                    self.lt_max,
                )
            )


        return int(
            self.rng.integers(
                self.lt_min,
                self.lt_max + 1,
            )
        )


    def export_state(self):
        return {
            "inventory": np.asarray(self.inv, dtype=float).copy(),
            "backlog": np.asarray(self.backlog, dtype=float).copy(),
            "pipeline": self._pipeline_totals().copy(),
            "capacity": np.asarray(self.capacity, dtype=float).copy(),
            "last_demand": float(self.last_demand_value),
            "num_echelons": int(self.num_echelons),
            "max_order": float(self.max_order),
        }

    def step(self, action: np.ndarray):
        self.t += 1
        action = np.asarray(action, dtype=np.float32).reshape(self.N)
        action = np.clip(action, 0.0, self.max_order)
        raw_action = action.copy()

        # 1) Arrivals with capacity-safe receiving.
        # Incoming shipments are accepted only up to available physical storage capacity.
        # Any excess is logged as rejected arrival quantity, not stored above capacity.
        arrival_rejected_units = 0.0
        arrival_rejection_events = 0
        for i in range(self.N):
            remaining = []
            for qty, arrival_time in self.transit[i]:
                qty = float(qty)
                if arrival_time <= self.t:
                    available_space = max(0.0, float(self.capacity[i] - self.inv[i]))
                    accepted = min(qty, available_space)
                    rejected = max(0.0, qty - accepted)
                    self.inv[i] += accepted
                    if rejected > self.capacity_tolerance:
                        arrival_rejected_units += rejected
                        arrival_rejection_events += 1
                else:
                    remaining.append((qty, arrival_time))
            self.transit[i] = remaining

        # Actual post-receiving capacity violation should now be zero except for numerical issues.
        post_arrival_excess = np.maximum(0.0, self.inv - self.capacity)
        post_arrival_excess[post_arrival_excess <= self.capacity_tolerance] = 0.0
        overflow_units = float(np.sum(post_arrival_excess))
        overflow_count = int(np.sum(post_arrival_excess > 0.0))
        if overflow_units > 0.0:
            # Defensive correction: keep the state physically feasible even if a bug or numerical issue occurs.
            self.capacity_violations += overflow_count
            self.inv = np.minimum(self.inv, self.capacity)
            self.inventory = self.inv  # keep alias aligned

        # Track raw attempted infeasibility before projection using the conservative inventory-position rule.
        attempted_excess = self._attempted_capacity_excess(raw_action)
        attempted_capacity_violations = int(np.any(attempted_excess > self.capacity_tolerance))

        # project actions only after arrivals are known
        if self.enable_action_projection:
            action = self.project_action(action)

        # 2) Customer demand at retailer
        customer_demand = self._sample_customer_demand()
        self.total_demand += customer_demand
        prev_customer_backlog = float(self.backlog[0])
        effective_customer_demand = customer_demand + prev_customer_backlog

        fulfilled_customer = float(min(self.inv[0], effective_customer_demand))
        self.inv[0] -= fulfilled_customer
        self.backlog[0] = effective_customer_demand - fulfilled_customer

        # eventual service includes clearing historical backlog
        self.total_served_any += fulfilled_customer

        # same-period service only counts current-period demand served immediately
        served_current_period = float(min(customer_demand, max(0.0, fulfilled_customer - prev_customer_backlog)))
        self.total_served_same_period += served_current_period

        # 3) Update histories
        self.customer_demand_hist = np.roll(self.customer_demand_hist, -1)
        self.customer_demand_hist[-1] = customer_demand

        downstream_order_seen = np.zeros(self.N, dtype=np.float32)
        downstream_order_seen[0] = customer_demand
        for i in range(1, self.N):
            downstream_order_seen[i] = float(action[i - 1])
        self.order_hist = np.roll(self.order_hist, -1, axis=1)
        self.order_hist[:, -1] = downstream_order_seen

        # 4) Internal fulfillment: node i ships to i-1
        for i in range(1, self.N):
            effective_order = self.backlog[i] + action[i - 1]
            shipped = float(min(self.inv[i], effective_order))
            self.inv[i] -= shipped
            self.backlog[i] = effective_order - shipped
            if shipped > 0.0:
                lt = self._sample_lead_time(i - 1)
                self.transit[i - 1].append((shipped, self.t + lt))

        # 5) External source fulfills upstream supplier order
        if action[self.N - 1] > 0.0:
            lt = self._sample_lead_time(self.N - 1)
            self.transit[self.N - 1].append((float(action[self.N - 1]), self.t + lt))

        # 6) Reward
        fill_rate = self.total_served_any / max(1.0, self.total_demand)
        same_period_fill_rate = self.total_served_same_period / max(1.0, self.total_demand)

        holding = float(np.sum(self.inv * self.holding_cost))
        backlog_cost = float(np.sum(self.backlog * self.backlog_cost))
        ordering = float(np.sum(action * self.ordering_cost))

        if self.smoothness_type == "l2":
            smoothness_cost = float(self.smoothness_penalty * np.sum((action - self.prev_action) ** 2))
        else:
            smoothness_cost = float(self.smoothness_penalty * np.sum(np.abs(action - self.prev_action)))

        service_shortfall = max(0.0, self.service_level_target - same_period_fill_rate)

        reward = (
            -holding
            -backlog_cost
            -ordering
            -smoothness_cost
            -self.service_penalty * service_shortfall
            -self.capacity_penalty * (overflow_units + (arrival_rejected_units if self.penalize_rejected_arrivals else 0.0))
        )
        self.total_reward += reward

        # 7) detailed logging
        self._ep_holding_cost += float(holding)
        self._ep_ordering_cost += float(ordering)
        self._ep_stockout_cost += float(backlog_cost)
        self._ep_smoothness_cost += float(smoothness_cost)
        self._ep_reward += float(reward)
        self._ep_capacity_violations += int(overflow_count)
        self._ep_arrival_rejected_units += float(arrival_rejected_units)
        self._ep_arrival_rejection_events += int(arrival_rejection_events)
        self._ep_attempted_capacity_violations += int(attempted_capacity_violations)
        self._ep_total_demand += float(customer_demand)
        self._ep_total_served += float(fulfilled_customer)
        self._ep_total_served_same_period += float(served_current_period)
        self._ep_customer_backlog_sum += float(self.backlog[0])
        self._ep_system_backlog_sum += float(np.sum(self.backlog))
        self._ep_customer_backlog_periods += int(self.backlog[0] > 1e-9)
        self._ep_demand_series.append(float(customer_demand))
        for i in range(self.num_echelons):
            self._ep_inventory_series[i].append(float(self.inv[i]))
            self._ep_order_series[i].append(float(action[i]))
            self._ep_backlog_series[i].append(float(self.backlog[i]))
        self.last_demand_value = float(customer_demand)

        # 8) build outputs
        done = bool(self.t >= self.T)
        obs = self._get_obs()
        info = self._get_info(done=done)

        service_level_step = 1.0 if customer_demand <= 1e-12 else float(served_current_period / customer_demand)
        info.update({
            "raw_action": raw_action,
            "projected_action": action.copy(),
            "holding_cost": float(holding),
            "ordering_cost": float(ordering),
            "stockout_cost": float(backlog_cost),
            "smoothness_cost": float(smoothness_cost),
            "demand_step": float(customer_demand),
            "served_step": float(served_current_period),
            "fill_rate_step": float(service_level_step),
            "capacity_violations_step": int(overflow_count),
            "actual_capacity_violations_step": int(overflow_count),
            "actual_capacity_overflow_units_step": float(overflow_units),
            "arrival_rejected_units_step": float(arrival_rejected_units),
            "arrival_rejection_events_step": int(arrival_rejection_events),
            "attempted_capacity_violations_step": int(attempted_capacity_violations),
            "attempted_capacity_excess_units_step": float(np.sum(np.maximum(0.0, attempted_excess))),
            "max_inventory_minus_capacity_step": float(np.max(self.inv - self.capacity)),
            "customer_backlog_step": float(self.backlog[0]),
            "system_backlog_step": float(np.sum(self.backlog)),
        })

        if done:
            ep_fill_rate = 1.0 if self._ep_total_demand <= 1e-12 else float(self.total_served_any / self.total_demand)
            ep_same_period_fill_rate = (
                1.0 if self._ep_total_demand <= 1e-12 else float(self.total_served_same_period / self.total_demand)
            )
            bullwhip = {
                f"bullwhip_echelon_{i}": self._bullwhip_ratio(self._ep_order_series[i], self._ep_demand_series)
                for i in range(self.num_echelons)
            }
            mean_inventory = float(
                np.mean(np.concatenate([np.asarray(x, dtype=float) for x in self._ep_inventory_series]))
            ) if any(len(x) > 0 for x in self._ep_inventory_series) else 0.0

            info["episode_summary"] = {
                "episode_reward": float(self._ep_reward),
                "holding_cost": float(self._ep_holding_cost),
                "ordering_cost": float(self._ep_ordering_cost),
                "stockout_cost": float(self._ep_stockout_cost),
                "smoothness_cost": float(self._ep_smoothness_cost),
                "fill_rate": float(ep_fill_rate),
                "same_period_fill_rate": float(ep_same_period_fill_rate),
                "capacity_violations": int(self._ep_capacity_violations),
                "actual_capacity_violations": int(self._ep_capacity_violations),
                "arrival_rejected_units": float(self._ep_arrival_rejected_units),
                "arrival_rejection_events": int(self._ep_arrival_rejection_events),
                "attempted_capacity_violations": int(self._ep_attempted_capacity_violations),
                "mean_inventory": float(mean_inventory),
                "mean_customer_backlog": float(self._ep_customer_backlog_sum / max(1, self.t)),
                "mean_system_backlog": float(self._ep_system_backlog_sum / max(1, self.t)),
                "backlog_incidence_rate": float(self._ep_customer_backlog_periods / max(1, self.t)),
                "ending_customer_backlog": float(self.backlog[0]),
                "total_demand": float(self._ep_total_demand),
                "total_served": float(self._ep_total_served_same_period),
                **bullwhip,
            }

        self.prev_action = action.copy()
        return obs, reward, done, info

    def update_service_penalty(self, episodic_fill_rate: float) -> None:
        self.service_penalty = max(
            0.0,
            self.service_penalty + self.service_penalty_lr * (self.service_level_target - episodic_fill_rate),
        )


    def _attempted_capacity_excess(self, action: np.ndarray) -> np.ndarray:
        """
        Conservative inventory-position excess implied by a raw unprojected action.
        This is diagnostic only; it measures whether the raw policy proposal would exceed
        inventory-position capacity if accepted without projection.
        """
        action = np.asarray(action, dtype=float).reshape(self.N)
        excess = np.zeros(self.N, dtype=float)
        for i in range(self.N):
            pipeline_total = sum(qty for qty, _ in self.transit[i])
            owed_from_upstream = float(self.backlog[i + 1]) if i < self.N - 1 else 0.0
            projected_position = float(self.inv[i]) + pipeline_total + owed_from_upstream + float(action[i])
            excess[i] = max(0.0, projected_position - float(self.capacity[i]))
        return excess

    def project_action(self, action: np.ndarray) -> np.ndarray:
        """
        Conservative safety projection.

        For node i, future committed inflow includes:
        - items already in transit to i
        - backlog owed by upstream node i+1 to i (except for the top supplier which has external source)
        - the new order action[i]

        We cap the new order so that: inventory + committed_inflow + new_order <= capacity.
        This is intentionally conservative and avoids overflow even if no demand occurs before arrivals.
        """
        projected = action.copy()
        for i in range(self.N):
            pipeline_total = sum(qty for qty, _ in self.transit[i])
            owed_from_upstream = float(self.backlog[i + 1]) if i < self.N - 1 else 0.0
            committed_inflow = pipeline_total + owed_from_upstream
            remaining_capacity = max(0.0, float(self.capacity[i] - self.inv[i] - committed_inflow))
            projected[i] = min(projected[i], remaining_capacity)
        return projected

    def _pipeline_vector(self, i: int) -> np.ndarray:
        vec = np.zeros(self.pipeline_len, dtype=np.float32)
        for qty, arrival_time in self.transit[i]:
            delta = arrival_time - self.t
            if 1 <= delta <= self.pipeline_len:
                vec[delta - 1] += float(qty)
        return vec

    def _node_features(self) -> np.ndarray:
        features = []
        for i in range(self.N):
            pipeline = self._pipeline_vector(i)
            features.append([
                float(self.inv[i] / max(1.0, self.capacity[i])),
                float(self.backlog[i] / max(1.0, self.capacity[i])),
                float(np.sum(pipeline) / max(1.0, self.capacity[i])),
                float(self.order_hist[i, -1] / max(1.0, self.max_order)),
                float(np.mean(self.order_hist[i]) / max(1.0, self.max_order)),
            ])
        return np.asarray(features, dtype=np.float32)

    def _get_obs(self) -> dict:
        inventories = self.inv / np.maximum(1.0, self.capacity)
        backlogs = self.backlog / np.maximum(1.0, self.capacity)
        pipelines = np.concatenate(
            [self._pipeline_vector(i) / max(1.0, self.capacity[i]) for i in range(self.N)],
            axis=0,
        )
        order_hist_flat = (self.order_hist / max(1.0, self.max_order)).reshape(-1)
        time_frac = np.array([self.t / max(1, self.T)], dtype=np.float32)
        flat = np.concatenate([
            inventories.astype(np.float32),
            backlogs.astype(np.float32),
            pipelines.astype(np.float32),
            order_hist_flat.astype(np.float32),
            time_frac,
        ], axis=0).astype(np.float32)
        return {
            "flat": flat,
            "customer_demand_hist": (self.customer_demand_hist / max(1.0, self.max_order)).astype(np.float32),
            "node_features": self._node_features(),
        }

    def _get_info(self, done: bool) -> dict:
        fill_rate = self.total_served_any / max(1.0, self.total_demand)
        same_period_fill_rate = self.total_served_same_period / max(1.0, self.total_demand)
        info = {
            "t": self.t,
            "fill_rate": float(fill_rate),
            "same_period_fill_rate": float(same_period_fill_rate),
            "holding_cost_estimate": float(np.sum(self.inv * self.holding_cost)),
            "backlog_cost_estimate": float(np.sum(self.backlog * self.backlog_cost)),
            "customer_backlog": float(self.backlog[0]),
            "system_backlog": float(np.sum(self.backlog)),
            "capacity_violations": int(self.capacity_violations),
            "actual_capacity_violations": int(self.capacity_violations),
            "service_penalty": float(self.service_penalty),
        }
        if done:
            info.update({
                "episode_reward": float(self.total_reward),
                "episode_fill_rate": float(fill_rate),
                "episode_same_period_fill_rate": float(same_period_fill_rate),
                "episode_capacity_violations": int(self.capacity_violations),
                "final_inventory": self.inv.copy(),
                "final_backlog": self.backlog.copy(),
            })
        return info

    @property
    def obs_dim(self) -> int:
        return int(self._get_obs()["flat"].shape[0])

    @property
    def history_dim(self) -> int:
        return int(self._get_obs()["customer_demand_hist"].shape[0])

    @property
    def node_feat_dim(self) -> int:
        return int(self._get_obs()["node_features"].shape[1])
