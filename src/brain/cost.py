"""Token usage and estimated CNY cost tracking for VLM calls."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading


@dataclass(frozen=True)
class UsageRecord:
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    cost_cny: float


@dataclass
class CostTracker:
    price_per_1m_input_cny: float
    price_per_1m_output_cny: float
    records: list[UsageRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        in_cost = (max(0, prompt_tokens) / 1_000_000.0) * self.price_per_1m_input_cny
        out_cost = (max(0, completion_tokens) / 1_000_000.0) * self.price_per_1m_output_cny
        return in_cost + out_cost

    def record(self, prompt_tokens: int, completion_tokens: int, latency_sec: float) -> UsageRecord:
        cost = self.estimate_cost(prompt_tokens, completion_tokens)
        rec = UsageRecord(
            prompt_tokens=max(0, int(prompt_tokens)),
            completion_tokens=max(0, int(completion_tokens)),
            latency_sec=max(0.0, float(latency_sec)),
            cost_cny=cost,
        )
        with self._lock:
            self.records.append(rec)
        return rec

    @property
    def total_calls(self) -> int:
        with self._lock:
            return len(self.records)

    @property
    def total_prompt_tokens(self) -> int:
        with self._lock:
            return sum(r.prompt_tokens for r in self.records)

    @property
    def total_completion_tokens(self) -> int:
        with self._lock:
            return sum(r.completion_tokens for r in self.records)

    @property
    def total_cost_cny(self) -> float:
        with self._lock:
            return sum(r.cost_cny for r in self.records)

    @property
    def avg_latency_sec(self) -> float:
        with self._lock:
            if not self.records:
                return 0.0
            return sum(r.latency_sec for r in self.records) / len(self.records)

    def summary(self) -> str:
        return (
            f"calls={self.total_calls} | "
            f"in={self.total_prompt_tokens:,} out={self.total_completion_tokens:,} | "
            f"est_cost=¥{self.total_cost_cny:.4f} | "
            f"avg_latency={self.avg_latency_sec:.2f}s"
        )
