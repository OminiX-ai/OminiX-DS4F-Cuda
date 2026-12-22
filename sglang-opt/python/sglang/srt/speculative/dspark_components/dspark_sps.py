from __future__ import annotations

import bisect
from typing import Optional

import msgspec


def floor_probe_index(edges: list[int], batch_tokens: int) -> int:
    idx = bisect.bisect_right(edges, batch_tokens) - 1
    return max(0, min(idx, len(edges) - 1))


class SpsCostTable(msgspec.Struct, frozen=True):
    sample_batch_tokens: list[int]
    sample_steps_per_sec: list[float]
    max_batch_tokens: int

    def __post_init__(self) -> None:
        if not self.sample_batch_tokens:
            raise ValueError("SpsCostTable requires at least one probe.")
        if self.sample_batch_tokens != sorted(set(self.sample_batch_tokens)):
            raise ValueError(
                "sample_batch_tokens must be strictly increasing (monotone-sorted "
                f"invariant), got {self.sample_batch_tokens}."
            )
        if len(self.sample_batch_tokens) != len(self.sample_steps_per_sec):
            raise ValueError(
                "sample_batch_tokens and sample_steps_per_sec must have equal length, "
                f"got {len(self.sample_batch_tokens)} vs {len(self.sample_steps_per_sec)}."
            )
        if self.max_batch_tokens < self.sample_batch_tokens[-1]:
            raise ValueError(
                "max_batch_tokens must be >= the largest probe, got "
                f"{self.max_batch_tokens} < {self.sample_batch_tokens[-1]}."
            )

    def lookup(self, batch_tokens: int) -> float:
        return self.sample_steps_per_sec[
            floor_probe_index(self.sample_batch_tokens, batch_tokens)
        ]

    def to_json(self) -> str:
        return msgspec.json.encode(self).decode("utf-8")

    @classmethod
    def from_json(cls, data: str) -> SpsCostTable:
        return msgspec.json.decode(data.encode("utf-8"), type=cls)


def _interp_clamped(xs: list[int], ys: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    hi = bisect.bisect_right(xs, x)
    lo = hi - 1
    frac = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + frac * (ys[hi] - ys[lo])


class SpsAdditiveCostTable(msgspec.Struct, frozen=True):
    bias_seconds: float
    bs_probes: list[int]
    alpha_seconds: list[float]
    m_probes: list[int]
    theta_seconds: list[float]

    def __post_init__(self) -> None:
        for name, probes, values in (
            ("bs", self.bs_probes, self.alpha_seconds),
            ("m", self.m_probes, self.theta_seconds),
        ):
            if not probes:
                raise ValueError(f"SpsAdditiveCostTable requires {name}_probes.")
            if probes != sorted(set(probes)):
                raise ValueError(
                    f"{name}_probes must be strictly increasing, got {probes}."
                )
            if len(probes) != len(values):
                raise ValueError(
                    f"{name}_probes and its values must have equal length, got "
                    f"{len(probes)} vs {len(values)}."
                )
        if self.bias_seconds <= 0:
            raise ValueError(f"bias_seconds must be > 0, got {self.bias_seconds}.")

    def step_time(self, *, num_reqs: int, budget: int) -> float:
        return (
            self.bias_seconds
            + _interp_clamped(self.bs_probes, self.alpha_seconds, float(num_reqs))
            + _interp_clamped(
                self.m_probes, self.theta_seconds, float(num_reqs + budget)
            )
        )

    def to_json(self) -> str:
        return msgspec.json.encode(self).decode("utf-8")

    @classmethod
    def from_json(cls, data: str) -> SpsAdditiveCostTable:
        return msgspec.json.decode(data.encode("utf-8"), type=cls)


def profile_sps_table(
    *,
    probes: list[tuple[int, float]],
    max_batch_tokens: Optional[int] = None,
) -> SpsCostTable:
    if not probes:
        raise ValueError("profile_sps_table requires at least one probe.")

    sorted_probes = sorted(probes, key=lambda probe: probe[0])

    sample_batch_tokens: list[int] = []
    sample_steps_per_sec: list[float] = []
    for batch_tokens, steps_per_sec in sorted_probes:
        batch_tokens = int(batch_tokens)
        if batch_tokens < 1:
            raise ValueError(
                f"profile_sps_table requires batch_tokens >= 1, got {batch_tokens}."
            )
        if sample_batch_tokens and batch_tokens == sample_batch_tokens[-1]:
            raise ValueError(
                "profile_sps_table requires unique batch_tokens per probe; "
                f"batch_tokens={batch_tokens} appears more than once. Median the "
                "repeated samples per batch_tokens before calling the assembler."
            )
        sample_batch_tokens.append(batch_tokens)
        sample_steps_per_sec.append(float(steps_per_sec))

    resolved_max = (
        int(max_batch_tokens)
        if max_batch_tokens is not None
        else sample_batch_tokens[-1]
    )
    return SpsCostTable(
        sample_batch_tokens=sample_batch_tokens,
        sample_steps_per_sec=sample_steps_per_sec,
        max_batch_tokens=resolved_max,
    )


def load_sps_table_from_path(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = f.read()
    if '"bias_seconds"' in data:
        return SpsAdditiveCostTable.from_json(data)
    return SpsCostTable.from_json(data)


def build_uninitialized_sps_table(*, max_batch_tokens: int) -> SpsCostTable:
    return SpsCostTable(
        sample_batch_tokens=[1],
        sample_steps_per_sec=[1.0],
        max_batch_tokens=max_batch_tokens,
    )


def is_uninitialized_sps_table(
    table: SpsCostTable | SpsAdditiveCostTable | "OnlineSpsCostModel",
) -> bool:
    if isinstance(table, (SpsAdditiveCostTable, OnlineSpsCostModel)):
        return False
    return len(table.sample_batch_tokens) <= 1


class OnlineSpsCostModel:
    """Online exponentially-weighted affine latency model for DSpark compact verify.

    Models decode step latency as ``t(m) = bias + slope * m`` (seconds) where
    ``m`` is the total verify token count. Optionally seeds its prior from an
    offline ``SpsCostTable`` or ``SpsAdditiveCostTable`` and continuously
    calibrates against observed inter-step decode intervals without GPU syncs.
    """

    def __init__(
        self,
        *,
        prior_bias_sec: Optional[float] = None,
        prior_slope_sec: Optional[float] = None,
        has_prior: bool = False,
        max_batch_tokens: int = 1024,
        decay: float = 0.98,
        min_samples: int = 16,
        min_var_x: float = 16.0,
        ridge_slope: float = 64.0,
        tp_synced: bool = False,
    ) -> None:
        self.max_batch_tokens = max(1, int(max_batch_tokens))
        self.decay = float(decay)
        self.min_samples = max(1, int(min_samples))
        self.min_var_x = float(min_var_x)
        self.ridge_slope = float(ridge_slope)
        self._has_prior = bool(has_prior)
        self._tp_synced = bool(tp_synced)
        self._prior_bias = (
            float(prior_bias_sec) if prior_bias_sec is not None else 0.015
        )
        self._prior_slope = (
            max(0.0, float(prior_slope_sec)) if prior_slope_sec is not None else 1.5e-4
        )
        self.bias_seconds = self._prior_bias
        self.slope_seconds = self._prior_slope
        self._synced_bias = self._prior_bias
        self._synced_slope = self._prior_slope
        self._synced_ready = self._has_prior
        self.num_observations = 0
        self.num_rejected_outliers = 0
        self._w_sum = 0.0
        self._sx = 0.0
        self._sy = 0.0
        self._sxx = 0.0
        self._sxy = 0.0

    @classmethod
    def from_prior(
        cls,
        prior: Optional[SpsCostTable | SpsAdditiveCostTable],
        *,
        max_batch_tokens: int = 1024,
        tp_synced: bool = False,
    ) -> "OnlineSpsCostModel":
        if prior is None or is_uninitialized_sps_table(prior):
            max_tok = (
                prior.max_batch_tokens
                if isinstance(prior, SpsCostTable)
                else max_batch_tokens
            )
            return cls(has_prior=False, max_batch_tokens=max_tok, tp_synced=tp_synced)
        if isinstance(prior, SpsAdditiveCostTable):
            xs = [float(x) for x in prior.m_probes]
            alpha_mid = prior.alpha_seconds[len(prior.alpha_seconds) // 2]
            ys = [float(prior.bias_seconds + alpha_mid + t) for t in prior.theta_seconds]
            max_tok = max(max_batch_tokens, int(prior.m_probes[-1]))
        else:
            xs = [float(x) for x in prior.sample_batch_tokens]
            ys = [1.0 / max(float(s), 1e-6) for s in prior.sample_steps_per_sec]
            max_tok = max(max_batch_tokens, int(prior.max_batch_tokens))
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        var_x = sum((x - mx) ** 2 for x in xs)
        cov_xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        slope = max(0.0, cov_xy / var_x) if var_x > 1e-9 else 0.0
        bias = max(1e-4, my - slope * mx)
        return cls(
            prior_bias_sec=bias,
            prior_slope_sec=slope,
            has_prior=True,
            max_batch_tokens=max_tok,
            tp_synced=tp_synced,
        )

    @property
    def effective_bias_seconds(self) -> float:
        return self._synced_bias if self._tp_synced else self.bias_seconds

    @property
    def effective_slope_seconds(self) -> float:
        return self._synced_slope if self._tp_synced else self.slope_seconds

    @property
    def is_ready(self) -> bool:
        if self._tp_synced:
            return self._synced_ready
        return self._has_prior or self.num_observations >= self.min_samples

    def export_params(self) -> tuple[float, float, bool]:
        return (
            self.bias_seconds,
            self.slope_seconds,
            self._has_prior or self.num_observations >= self.min_samples,
        )

    def apply_synced_params(
        self, bias_seconds: float, slope_seconds: float, ready: bool
    ) -> None:
        self._synced_bias = max(1e-4, float(bias_seconds))
        self._synced_slope = max(0.0, float(slope_seconds))
        self._synced_ready = bool(ready)

    def step_time(self, batch_tokens: int) -> float:
        m = max(1, int(batch_tokens))
        return max(
            1e-5, self.effective_bias_seconds + self.effective_slope_seconds * float(m)
        )

    def lookup(self, batch_tokens: int) -> float:
        return 1.0 / self.step_time(batch_tokens)

    def observe(self, *, batch_tokens: int, step_seconds: float) -> bool:
        dt = float(step_seconds)
        if batch_tokens <= 0 or dt <= 1e-4 or dt > 1.0:
            return False
        x = float(batch_tokens)
        if self.num_observations >= 8:
            pred = self.step_time(batch_tokens)
            if dt < 0.35 * pred or dt > 2.8 * pred:
                self.num_rejected_outliers += 1
                return False

        d = self.decay
        self._w_sum = self._w_sum * d + 1.0
        self._sx = self._sx * d + x
        self._sy = self._sy * d + dt
        self._sxx = self._sxx * d + x * x
        self._sxy = self._sxy * d + x * dt
        self.num_observations += 1

        mx = self._sx / self._w_sum
        my = self._sy / self._w_sum
        var_x = max(0.0, self._sxx / self._w_sum - mx * mx)
        cov_xy = self._sxy / self._w_sum - mx * my

        if var_x >= self.min_var_x:
            eff_ridge = self.ridge_slope / max(self._w_sum, 1.0)
            slope = (cov_xy + eff_ridge * self._prior_slope) / (var_x + eff_ridge)
            slope = max(0.0, slope)
        else:
            prior_at_mx = max(self._prior_bias + self._prior_slope * mx, 1e-6)
            scale = my / prior_at_mx
            slope = max(0.0, self._prior_slope * scale)

        max_slope = (0.8 * my) / max(mx, 1.0)
        slope = min(slope, max_slope)
        bias = max(1e-4, my - slope * mx)

        self.bias_seconds = bias
        self.slope_seconds = slope
        return True

    def snapshot(self) -> dict[str, float | int | bool]:
        return {
            "ready": self.is_ready,
            "observations": self.num_observations,
            "rejected_outliers": self.num_rejected_outliers,
            "bias_ms": self.bias_seconds * 1000.0,
            "slope_us_per_tok": self.slope_seconds * 1e6,
        }
