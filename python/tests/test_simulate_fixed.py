import sys
import sysconfig
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from opencct import (
    Constant,
    Exponential,
    SimulationResult,
    SimulationSummary,
    TimeUnit,
    simulate,
    simulate_fixed,
)


class SimulateFixedTests(unittest.TestCase):
    def test_completes_calls_and_reports_the_queue_at_cutoff(self) -> None:
        result = simulate_fixed(
            interarrival_seconds=(2.0, 3.0),
            agents_per_type=(1, 1),
            service_seconds=((3.0, None), (None, 4.0)),
            cutoff_seconds=8.0,
        )
        self.assertEqual(result, SimulationSummary(4, 1, 0.5))

    def test_accepts_a_run_without_arrivals(self) -> None:
        result = simulate_fixed(
            interarrival_seconds=(5.0,),
            agents_per_type=(1,),
            service_seconds=((1.0,),),
            cutoff_seconds=5.0,
        )
        self.assertEqual(result, SimulationSummary(0, 0, None))

    def test_rejects_an_interval_that_rounds_to_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one nanosecond"):
            simulate_fixed(
                interarrival_seconds=(1e-10,),
                agents_per_type=(1,),
                service_seconds=((1.0,),),
                cutoff_seconds=5.0,
            )

    def test_rejects_a_call_type_without_an_eligible_agent(self) -> None:
        with self.assertRaisesRegex(ValueError, "Call type 1"):
            simulate_fixed(
                interarrival_seconds=(2.0, 3.0),
                agents_per_type=(1,),
                service_seconds=((1.0, None),),
                cutoff_seconds=5.0,
            )


class SimulateTests(unittest.TestCase):
    def test_runs_concurrent_simulations_with_shared_distributions(self) -> None:
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
            assert is_gil_enabled is not None
            self.assertFalse(is_gil_enabled())

        arrival = Exponential(rate=0.5, unit=TimeUnit.SECONDS)
        service = Constant(3)

        def staffing_run(seed: int) -> SimulationResult:
            return simulate(
                arrival_distributions=(arrival,),
                agents_per_type=(2,),
                service_distributions=((service,),),
                cutoff=500.0,
                seed=seed,
            )

        seeds = range(8)
        expected = [staffing_run(seed).to_columns() for seed in seeds]
        with ThreadPoolExecutor(max_workers=4) as executor:
            actual = [
                result.to_columns() for result in executor.map(staffing_run, seeds)
            ]

        self.assertEqual(actual, expected)

    def test_timedelta_durations_preserve_microseconds_at_the_cutoff(self) -> None:
        interval = Constant(timedelta(microseconds=5))
        result = simulate(
            arrival_distributions=(interval,),
            agents_per_type=(1,),
            service_distributions=((interval,),),
            cutoff=timedelta(microseconds=10),
        )
        self.assertEqual(
            (result.served, result.waiting, result.average_wait_seconds), (1, 0, 0.0)
        )

    def test_rejects_negative_timedelta(self) -> None:
        with self.assertRaises(ValueError):
            Constant(timedelta(microseconds=-1))

    def test_seed_controls_a_mixed_distribution_run(self) -> None:
        def staffing_run(seed: int) -> SimulationResult:
            return simulate(
                arrival_distributions=(
                    Exponential(rate=0.5, unit=TimeUnit.SECONDS),
                    Exponential(rate=0.3, unit=TimeUnit.SECONDS),
                ),
                agents_per_type=(1, 1),
                service_distributions=((Constant(3), None), (Constant(4), Constant(6))),
                cutoff=60.0,
                seed=seed,
            )

        first = staffing_run(42)
        self.assertGreater(first.served, 0)
        self.assertEqual(first.to_columns(), staffing_run(42).to_columns())
        self.assertNotEqual(first.to_columns(), staffing_run(43).to_columns())

    def test_equivalent_exponential_rates_in_minutes_and_seconds(self) -> None:
        def staffing_run(arrival: Exponential) -> SimulationResult:
            return simulate(
                arrival_distributions=(arrival,),
                agents_per_type=(1,),
                service_distributions=((Constant(timedelta(seconds=3)),),),
                cutoff=timedelta(minutes=1),
                seed=42,
            )

        per_second = staffing_run(Exponential(rate=0.5, unit=TimeUnit.SECONDS))
        per_minute = staffing_run(Exponential(rate=30.0, unit=TimeUnit.MINUTES))
        self.assertGreater(per_second.served, 0)
        self.assertEqual(per_second.to_columns(), per_minute.to_columns())

    def test_rejects_invalid_exponential_rates(self) -> None:
        for rate in (0.0, -1.0, float("inf"), float("nan")):
            with (
                self.subTest(rate=rate),
                self.assertRaisesRegex(ValueError, "rate must be finite and positive"),
            ):
                Exponential(rate, unit=TimeUnit.SECONDS)

    def test_rejects_an_exponential_sample_that_overflows_in_its_unit(self) -> None:
        with self.assertRaisesRegex(ValueError, "largest sample"):
            Exponential(rate=1e-14, unit=TimeUnit.DAYS)

    def test_rejects_arrival_mean_that_rounds_to_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one nanosecond"):
            simulate(
                arrival_distributions=(Exponential(rate=1e20, unit=TimeUnit.SECONDS),),
                agents_per_type=(1,),
                service_distributions=((Constant(1),),),
                cutoff=5.0,
                seed=42,
            )
