from __future__ import annotations

import time
from enum import Enum
from typing import Any, Dict, List

WATCHDOG_HEARTBEAT_TIMEOUT = 60.0


class RankState(str, Enum):
    HEALTHY = "healthy"
    DIAGNOSING = "diagnosing"
    UNHEALTHY = "unhealthy"
    UNREACHABLE = "unreachable"
    DEAD = "dead"


class FaultToleranceState:
    def __init__(
        self,
        *,
        dp_size: int,
        strategy: str,
    ):
        self.strategy = strategy
        self.expected_dp_mask = [True] * dp_size
        self.exited_dp_ranks: set[int] = set()
        self.unhealthy_dp_ranks: set[int] = set()
        self.diagnosing_dp_ranks: set[int] = set()
        self.fault_info_by_rank: dict[int, dict] = {}
        self._watchdog_heartbeats: dict[int, tuple[float, list[int]]] = {}

    @property
    def cluster_paused(self) -> bool:
        return bool(self.diagnosing_dp_ranks or self.unhealthy_dp_ranks)

    def expected_dp_ranks(self) -> List[int]:
        return [rank for rank, expected in enumerate(self.expected_dp_mask) if expected]

    def observe_watchdog_heartbeat(
        self, first_global_rank: int, dp_ranks: list[int]
    ) -> None:
        self._watchdog_heartbeats[first_global_rank] = (time.monotonic(), dp_ranks)

    def _rank_state(self, rank: int, unreachable: set[int]) -> RankState:
        if not self.expected_dp_mask[rank] or rank in self.exited_dp_ranks:
            return RankState.DEAD
        if rank in self.diagnosing_dp_ranks:
            return RankState.DIAGNOSING
        if rank in self.unhealthy_dp_ranks:
            return RankState.UNHEALTHY
        if rank in unreachable:
            return RankState.UNREACHABLE
        return RankState.HEALTHY

    def status_response(self, dp_size: int) -> Dict[str, Any]:
        now = time.monotonic()
        unreachable = {
            rank
            for seen, ranks in self._watchdog_heartbeats.values()
            if now - seen >= WATCHDOG_HEARTBEAT_TIMEOUT
            for rank in ranks
        }
        engines = []
        for rank in range(dp_size):
            status = self._rank_state(rank, unreachable)
            entry = {"id": rank, "status": status.value}
            if status == RankState.UNHEALTHY:
                entry.update(self.fault_info_by_rank.get(rank, {}))
            engines.append(entry)
        return {
            "schema_version": 1,
            "total_engines": dp_size,
            "engines": engines,
        }

    def clear_fault(self, rank: int) -> None:
        self.diagnosing_dp_ranks.discard(rank)
        self.unhealthy_dp_ranks.discard(rank)
        self.fault_info_by_rank.pop(rank, None)

    def observe_rank_fault(
        self, rank: int, message: str = "", mask: list[int] | None = None
    ) -> None:
        if self.strategy == "pause" and self.expected_dp_mask[rank]:
            self.diagnosing_dp_ranks.discard(rank)
            self.unhealthy_dp_ranks.add(rank)
            if message:
                self.fault_info_by_rank[rank] = {"fault_info": message}
                if mask is not None:
                    self.fault_info_by_rank[rank]["mask"] = mask
