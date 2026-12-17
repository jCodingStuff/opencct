import unittest
from datetime import timedelta
from sys import float_info

from opencct import (
    Beta,
    Composite,
    Constant,
    Empirical,
    GammaErlang,
    LogNormal,
    Normal,
    Pareto,
    TimeUnit,
    Triangular,
    Uniform,
    Weibull,
    simulate,
)


class DistributionTests(unittest.TestCase):
    def test_distributions_work_for_both_arrivals_and_service(self) -> None:
        seconds = TimeUnit.SECONDS
        distributions = (
            Beta(alpha=2, beta=2, unit=seconds),
            Empirical((timedelta(seconds=1), 2.0, 2.0)),
            GammaErlang(alpha=2, theta=1, unit=seconds),
            LogNormal(mu=0, sigma=0.5, unit=seconds),
            Normal(mu=0, sigma=1, unit=seconds),
            Pareto(xm=1, alpha=1, unit=seconds),
            Triangular(a=1, b=3, c=2, unit=seconds),
            Uniform(min=1, max=3, unit=seconds),
            Weibull(scale=2, shape=3, unit=seconds),
        )
        for distribution in distributions:
            with self.subTest(distribution=type(distribution).__name__):
                result = simulate(
                    arrival_distributions=(distribution,),
                    agents_per_type=(2,),
                    service_distributions=((distribution,),),
                    cutoff=timedelta(seconds=30),
                    seed=42,
                )
                self.assertGreater(result.served, 0)

    def test_empirical_preserves_timedelta_and_owns_its_observations(self) -> None:
        interval = timedelta(microseconds=5)
        samples = [interval]
        arrivals = Empirical(samples)
        samples.clear()
        result = simulate(
            arrival_distributions=(arrivals,),
            agents_per_type=(1,),
            service_distributions=((Constant(interval),),),
            cutoff=timedelta(microseconds=10),
            seed=42,
        )
        self.assertEqual(
            (result.served, result.waiting, result.average_wait_seconds), (1, 0, 0.0)
        )

    def test_distribution_validation(self) -> None:
        seconds = TimeUnit.SECONDS
        invalid_inputs = (
            (lambda: Empirical(()), "at least one sample"),
            (lambda: Uniform(3, 1, seconds), "0 <= min"),
            (lambda: Triangular(1, 2, 3, seconds), "0 <= a"),
            (lambda: Normal(float("nan"), 1, seconds), "mu must be finite"),
            (lambda: LogNormal(1, 0, seconds), "sigma must be finite and positive"),
            (lambda: LogNormal(50, 1, seconds), "largest sample"),
            (lambda: GammaErlang(1, -1, seconds), "theta must be finite and positive"),
            (lambda: Weibull(1, 0, seconds), "shape must be finite and positive"),
            (lambda: Pareto(1, 0, seconds), "alpha must be finite and positive"),
            (
                lambda: Beta(1, float("inf"), seconds),
                "beta must be finite and positive",
            ),
        )
        for construct, message in invalid_inputs:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                construct()

    def test_beta_samples_when_the_gamma_ratio_underflows_or_overflows(self) -> None:
        for shape in (float_info.min, float_info.max):
            with self.subTest(shape=shape):
                services = Beta(shape, shape, TimeUnit.SECONDS)
                result = simulate(
                    arrival_distributions=(Constant(1),),
                    agents_per_type=(1,),
                    service_distributions=((services,),),
                    cutoff=10,
                    seed=42,
                )
                self.assertEqual(
                    (result.served, result.waiting, result.average_wait_seconds),
                    (9, 0, 0.0),
                )

    def test_beta_with_subnanosecond_mean_is_rejected_for_arrivals(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one nanosecond"):
            simulate(
                arrival_distributions=(Beta(1.0, 1e20, TimeUnit.SECONDS),),
                agents_per_type=(1,),
                service_distributions=((Constant(1),),),
                cutoff=timedelta(seconds=5),
                seed=42,
            )


class CompositeTests(unittest.TestCase):
    def test_arrival_schedule_uses_the_distribution_active_when_drawing(self) -> None:
        # Draw at t=4 with the first interval to schedule an arrival at t=8.
        # The draw at t=8 uses the second interval, so the final arrival is t=9.
        for boundary in (5, 8):
            with self.subTest(boundary=boundary):
                arrivals = Composite(
                    [(0, Constant(4)), (timedelta(seconds=boundary), Constant(1))]
                )
                result = simulate(
                    arrival_distributions=(arrivals,),
                    agents_per_type=(1,),
                    service_distributions=((Constant(0),),),
                    cutoff=timedelta(seconds=10),
                )
                self.assertEqual(
                    (result.served, result.waiting, result.average_wait_seconds),
                    (3, 0, 0.0),
                )

    def test_service_schedule_switches_when_service_starts_at_a_boundary(self) -> None:
        service = Composite(
            [(timedelta(0), Constant(0)), (4, Empirical([timedelta(seconds=3)]))]
        )
        result = simulate(
            arrival_distributions=(Constant(2),),
            agents_per_type=(1,),
            service_distributions=((service,),),
            cutoff=8,
            seed=42,
        )
        self.assertEqual(
            (result.served, result.waiting, result.average_wait_seconds), (3, 0, 1 / 3)
        )

    def test_rejects_invalid_schedules(self) -> None:
        duration = Constant(1)
        invalid = (
            ([], "at least one entry"),
            ([(1, duration)], "start at time zero"),
            ([(0, duration), (5, duration), (3, duration)], "strictly increasing"),
            ([(0, duration), (0, duration)], "strictly increasing"),
        )
        for entries, message in invalid:
            with (
                self.subTest(entries=entries),
                self.assertRaisesRegex(ValueError, message),
            ):
                Composite(entries)

    def test_rejects_an_arrival_stage_that_cannot_advance_time(self) -> None:
        arrivals = Composite([(0, Constant(1)), (4, Empirical([0]))])
        with self.assertRaisesRegex(ValueError, "at least one nanosecond"):
            simulate(
                arrival_distributions=(arrivals,),
                agents_per_type=(1,),
                service_distributions=((Constant(1),),),
                cutoff=8,
            )
