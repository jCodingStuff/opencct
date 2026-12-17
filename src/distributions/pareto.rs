//! Pareto distribution

use rand::{Rng, RngExt, distr::OpenClosed01};
use std::time::Duration;

use super::{Distribution, TimeVaryingParameterFunction};
use crate::{Float, time::TimeUnit};

/// Pareto distribution.
///
/// # Example
/// ```
/// use std::time::Duration;
/// use rand::rngs::StdRng;
/// use opencct::distributions::{Distribution, Pareto};
/// use opencct::TimeUnit;
///
/// let mut rng = rand::make_rng::<StdRng>();
/// let dist = Pareto::new(1.0, 3.0, TimeUnit::Seconds);
/// let sample = dist.sample_at_t0(&mut rng);
/// println!("Sampled value: {:?}", sample);
/// ```
#[derive(Debug, Copy, Clone)]
pub struct Pareto {
    /// Scale parameter
    xm: Float,
    /// Shape parameter
    alpha: Float,
    /// Time unit
    unit: TimeUnit,
}

impl Pareto {
    /// Create a new [Pareto] distribution with given shape and scale values.
    /// # Arguments
    /// * `xm` - Scale
    /// * `alpha` - Shape
    /// * `unit` - The [TimeUnit] that the distribution samples.
    /// # Returns
    /// * A new [Pareto].
    /// # Panic
    /// This function panics if either `xm` or `alpha` are <= 0
    pub fn new(xm: Float, alpha: Float, unit: TimeUnit) -> Self {
        assert!(xm > 0.0 && alpha > 0.0, "Invalid xm {xm} or alpha {alpha}");
        Self { xm, alpha, unit }
    }
}

impl Distribution for Pareto {
    fn sample(&self, _: Duration, rng: &mut dyn Rng) -> Duration {
        let uniform = rng.sample::<Float, _>(OpenClosed01);
        let raw = self.xm / uniform.powf(1.0 / self.alpha);
        self.unit.to(raw)
    }

    fn mean(&self, _: Duration) -> Duration {
        let raw = if self.alpha <= 1.0 {
            Float::INFINITY
        } else {
            self.alpha * self.xm / (self.alpha - 1.0)
        };
        self.unit.to(raw)
    }

    fn variance(&self, _: Duration) -> Duration {
        let raw = if self.alpha <= 2.0 {
            Float::INFINITY
        } else {
            self.xm.powi(2) * self.alpha / ((self.alpha - 1.0).powi(2) * (self.alpha - 2.0))
        };
        self.unit.to2(raw)
    }
}

/// Pareto distribution with time-varying shape and scale.
///
/// # Example
/// ```
/// use std::time::Duration;
/// use rand::rngs::StdRng;
/// use opencct::distributions::{Distribution, ParetoTV};
/// use opencct::TimeUnit;
///
/// let mut rng = rand::make_rng::<StdRng>();
/// let dist = ParetoTV::new(
///     Box::new(|t| 1.0 + TimeUnit::Seconds.from(t) * 0.1),
///     Box::new(|t| 3.0 + TimeUnit::Seconds.from(t) * 0.1),
///     TimeUnit::Seconds,
/// );
/// let sample = dist.sample(Duration::from_secs(10), &mut rng);
/// println!("Sampled value: {:?}", sample);
/// ```
pub struct ParetoTV {
    /// Scale parameter
    xm: TimeVaryingParameterFunction,
    /// Shape parameter
    alpha: TimeVaryingParameterFunction,
    /// Time unit
    unit: TimeUnit,
}

impl ParetoTV {
    /// Create a new [ParetoTV] distribution with given shape and scale functions.
    /// # Arguments
    /// * `xm` - Function to compute the scale at a given time. Must be > 0 for any t >= 0
    /// * `alpha` - Function to compute the shape at a given time. Must be > 0 for any t >= 0
    /// * `unit` - The [TimeUnit] that the distribution samples.
    /// # Returns
    /// * A new [ParetoTV].
    /// # Be careful!
    /// `xm` and `alpha` values are not checked in release mode! Make sure you fulfill the contract!
    pub fn new(
        xm: TimeVaryingParameterFunction,
        alpha: TimeVaryingParameterFunction,
        unit: TimeUnit,
    ) -> Self {
        Self { xm, alpha, unit }
    }

    /// Get the parameters (xm, alpha) of the distribution at a given point in time
    fn get_parameters_at(&self, at: Duration) -> (Float, Float) {
        let (xm, alpha) = ((self.xm)(at), (self.alpha)(at));
        assert!(
            xm > 0.0 && alpha > 0.0,
            "Invalid xm {xm} or alpha {alpha} bound at {at:?}"
        );
        (xm, alpha)
    }
}

impl Distribution for ParetoTV {
    /// See [Distribution::sample]
    /// # Panic
    /// This function will panic if at the requested time the shape or scale are <= 0.
    fn sample(&self, at: Duration, rng: &mut dyn Rng) -> Duration {
        let (xm, alpha) = self.get_parameters_at(at);
        let uniform = rng.sample::<Float, _>(OpenClosed01);
        let raw = xm / uniform.powf(1.0 / alpha);
        self.unit.to(raw)
    }

    /// See [Distribution::mean]
    /// # Panic
    /// This function will panic if at the requested time the shape or scale are <= 0.
    fn mean(&self, at: Duration) -> Duration {
        let (xm, alpha) = self.get_parameters_at(at);
        let raw = if alpha <= 1.0 {
            Float::INFINITY
        } else {
            alpha * xm / (alpha - 1.0)
        };
        self.unit.to(raw)
    }

    /// See [Distribution::variance]
    /// # Panic
    /// This function will panic if at the requested time the shape or scale are <= 0.
    fn variance(&self, at: Duration) -> Duration {
        let (xm, alpha) = self.get_parameters_at(at);
        let raw = if alpha <= 2.0 {
            Float::INFINITY
        } else {
            xm.powi(2) * alpha / ((alpha - 1.0).powi(2) * (alpha - 2.0))
        };
        self.unit.to2(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{BasicStatistics, ZeroRng, assert_close};
    use rand::{SeedableRng, rngs::StdRng};

    // A shape greater than four gives the variance estimator a finite variance.
    const MOMENT_TEST_SHAPE: Float = 6.0;
    const MOMENT_TEST_SAMPLES: usize = 100_000;

    #[test]
    fn sampling_handles_zero_rng_words() {
        let pareto = Pareto::new(1.0, 3.0, TimeUnit::Seconds);
        let pareto_tv = ParetoTV::new(Box::new(|_| 1.0), Box::new(|_| 3.0), TimeUnit::Seconds);
        let distributions: [&dyn Distribution; 2] = [&pareto, &pareto_tv];

        for distribution in distributions {
            assert!(distribution.sample_at_t0(&mut ZeroRng) >= Duration::from_secs(1));
        }
    }

    mod pareto {
        use super::*;

        #[test]
        fn samples_above_xm() {
            let dist = Pareto::new(1.0, 3.0, TimeUnit::Seconds);
            let mut rng = rand::make_rng::<StdRng>();
            for _ in 0..100 {
                let val = TimeUnit::Seconds.from(dist.sample_at_t0(&mut rng));
                assert!(val >= 1.0, "Sample {val} should be >= xm");
            }
        }

        #[test]
        #[should_panic]
        fn invalid_xm_panics() {
            let _ = Pareto::new(0.0, 1.0, TimeUnit::Seconds);
        }

        #[test]
        #[should_panic]
        fn invalid_alpha_panics() {
            let _ = Pareto::new(1.0, 0.0, TimeUnit::Seconds);
        }

        #[test]
        #[ignore]
        fn mean_and_variance() {
            let dist = Pareto::new(1.0, MOMENT_TEST_SHAPE, TimeUnit::Seconds);
            let mut rng = StdRng::seed_from_u64(42);
            let samples = dist.sample_n_at_t0(MOMENT_TEST_SAMPLES, &mut rng);

            let stats = BasicStatistics::compute(&samples);

            assert_close(stats.mean(), dist.mean_at_t0(), 0.05, "Pareto mean");
            assert_close(
                stats.variance(),
                dist.variance_at_t0(),
                0.10,
                "Pareto variance",
            );
        }
    }

    mod pareto_tv {
        use super::*;

        #[test]
        fn samples_positive() {
            let dist = ParetoTV::new(
                Box::new(|t| 1.0 + TimeUnit::Seconds.from(t) * 0.1),
                Box::new(|_| 2.0),
                TimeUnit::Seconds,
            );
            let mut rng = rand::make_rng::<StdRng>();
            for i in 0..10 {
                let t = Duration::from_secs(i);
                let val = TimeUnit::Seconds.from(dist.sample(t, &mut rng));
                let expected_xm = 1.0 + i as Float * 0.1;
                assert!(
                    val >= expected_xm,
                    "Sample {val} below xm {expected_xm} at t={t:?}"
                );
            }
        }

        #[test]
        fn reports_moments_for_shape_three() {
            let dist = ParetoTV::new(
                Box::new(|t| 1.0 + TimeUnit::Seconds.from(t) * 0.2),
                Box::new(|_| 3.0),
                TimeUnit::Seconds,
            );
            let at = Duration::from_secs(20);

            assert_eq!(dist.mean(at), Duration::from_millis(7500));
            assert_eq!(dist.variance(at), Duration::from_millis(18_750));
        }

        #[test]
        #[ignore]
        fn mean_and_variance_time_varying() {
            let dist = ParetoTV::new(
                Box::new(|t| 1.0 + TimeUnit::Seconds.from(t) * 0.2),
                Box::new(|_| MOMENT_TEST_SHAPE),
                TimeUnit::Seconds,
            );
            let mut rng = StdRng::seed_from_u64(42);

            // test at multiple time points
            for secs in [0, 5, 10, 20] {
                let t = Duration::from_secs(secs);
                let samples = dist.sample_n(MOMENT_TEST_SAMPLES, t, &mut rng);

                let stats = BasicStatistics::compute(&samples);

                assert_close(
                    stats.mean(),
                    dist.mean(t),
                    0.05,
                    &format!("ParetoTV mean at t={secs}"),
                );
                assert_close(
                    stats.variance(),
                    dist.variance(t),
                    0.10,
                    &format!("ParetoTV variance at t={secs}"),
                );
            }
        }
    }
}
