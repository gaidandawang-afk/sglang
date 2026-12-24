"""Coordinate an explicit FT pause at the scheduler's existing MLP sync."""


class FaultTolerancePause(Exception):
    """Interrupt scheduling before launching the next forward."""
