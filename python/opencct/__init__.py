"""Python bindings for OpenCCT."""

from collections.abc import Sequence
from datetime import timedelta
from typing import NamedTuple

from ._native import Agent as Agent
from ._native import Beta as Beta
from ._native import Call as Call
from ._native import Composite as Composite
from ._native import Constant as Constant
from ._native import Empirical as Empirical
from ._native import Exponential as Exponential
from ._native import GammaErlang as GammaErlang
from ._native import LogNormal as LogNormal
from ._native import Normal as Normal
from ._native import Pareto as Pareto
from ._native import SimulationResult as SimulationResult
from ._native import TimeUnit as TimeUnit
from ._native import Triangular as Triangular
from ._native import Uniform as Uniform
from ._native import Weibull as Weibull
from ._native import _Distribution
from ._native import simulate as _simulate

__all__ = [
    "Agent",
    "Beta",
    "Call",
    "Composite",
    "Constant",
    "Empirical",
    "Exponential",
    "GammaErlang",
    "LogNormal",
    "Normal",
    "Pareto",
    "SimulationResult",
    "SimulationSummary",
    "TimeUnit",
    "Triangular",
    "Uniform",
    "Weibull",
    "simulate",
    "simulate_fixed",
]


class SimulationSummary(NamedTuple):
    """Counts of served and waiting calls with the average wait among served calls."""

    served: int
    waiting: int
    average_wait_seconds: float | None


def simulate(
    *,
    arrival_distributions: Sequence[_Distribution],
    agents_per_type: Sequence[int],
    service_distributions: Sequence[Sequence[_Distribution | None]],
    cutoff: timedelta | float,
    seed: int | None = None,
) -> SimulationResult:
    """Run a simulation with one interarrival distribution per call type.

    Service distributions are indexed by agent type and then call type. Use
    None for incompatible pairs. Arrivals and service starts occur strictly
    before the cutoff, given as a timedelta or a number of seconds. Pass a
    seed to repeat a run with the same model. The result includes every call
    and the final agent states.
    """
    return _simulate(
        arrival_distributions,
        agents_per_type,
        service_distributions,
        cutoff,
        seed,
    )


def simulate_fixed(
    *,
    interarrival_seconds: Sequence[float],
    agents_per_type: Sequence[int],
    service_seconds: Sequence[Sequence[float | None]],
    cutoff_seconds: float,
) -> SimulationSummary:
    """Run a simulation with fixed interarrival intervals and service times.

    Each call type first arrives after its interval has elapsed. Service times
    are indexed by agent type and then call type. Use None for incompatible
    pairs. Arrivals and service starts occur strictly before the cutoff.
    """
    result = simulate(
        arrival_distributions=[Constant(seconds) for seconds in interarrival_seconds],
        agents_per_type=agents_per_type,
        service_distributions=[
            [Constant(seconds) if seconds is not None else None for seconds in row]
            for row in service_seconds
        ],
        cutoff=cutoff_seconds,
    )
    return SimulationSummary(result.served, result.waiting, result.average_wait_seconds)
