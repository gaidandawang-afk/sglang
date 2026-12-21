"""Coordinate an explicit FT pause at the scheduler's existing MLP sync."""

from dataclasses import dataclass


class FaultTolerancePause(Exception):
    """Interrupt scheduling before launching the next forward."""


@dataclass
class PauseVote:
    requested: bool = False

    def check(self, requested: bool) -> None:
        if requested:
            self.requested = False
            raise FaultTolerancePause("FaultTolerancePause")
