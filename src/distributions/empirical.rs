//! Empirical distribution over observed durations.

use super::Distribution;
use rand::{Rng, RngExt};
use std::time::Duration;

/// A distribution that draws uniformly from observed durations, with replacement.
///
/// Each entry has the same chance of being drawn. Repeated durations retain their
/// observed frequency.
///
/// # Example
/// ```
/// use opencct::distributions::{Distribution, Empirical};
/// use rand::{SeedableRng, rngs::StdRng};
/// use std::time::Duration;
///
/// let short = Duration::from_secs(60);
/// let long = Duration::from_secs(180);
/// let service = Empirical::from_samples(vec![short, short, long]);
/// let mut rng = StdRng::seed_from_u64(42);
/// assert!([short, long].contains(&service.sample_at_t0(&mut rng)));
/// ```
#[derive(Debug, Clone)]
pub struct Empirical {
    samples: Vec<Duration>,
    mean: Duration,
    variance_seconds_squared: f64,
}

impl Empirical {
    /// Takes ownership of the observations and computes their population moments.
    ///
    /// # Panics
    /// Panics if `samples` is empty.
    pub fn from_samples(samples: Vec<Duration>) -> Self {
        assert!(
            !samples.is_empty(),
            "Empirical requires at least one sample"
        );

        const NANOS_PER_SECOND: u128 = 1_000_000_000;
        let count = samples.len() as u128;
        // Sum seconds and nanoseconds separately so the mean keeps nanosecond precision.
        let (total_seconds, total_subsec_nanos) =
            samples
                .iter()
                .fold((0_u128, 0_u128), |(seconds, nanos), sample| {
                    (
                        seconds + u128::from(sample.as_secs()),
                        nanos + u128::from(sample.subsec_nanos()),
                    )
                });
        let mean_seconds = total_seconds / count;
        let remaining_nanos = (total_seconds % count) * NANOS_PER_SECOND + total_subsec_nanos;
        let mean = Duration::new(mean_seconds as u64, (remaining_nanos / count) as u32);

        // Center in integer nanoseconds before converting to seconds.
        let mean_nanos = mean.as_nanos() as i128;
        let fractional_nanos = (remaining_nanos % count) as f64 / count as f64;
        let variance_seconds_squared = samples
            .iter()
            .map(|sample| {
                let offset_nanos = (sample.as_nanos() as i128 - mean_nanos) as f64;
                let offset_seconds = (offset_nanos - fractional_nanos) * 1e-9;
                offset_seconds.powi(2)
            })
            .sum::<f64>()
            / count as f64;

        Self {
            samples,
            mean,
            variance_seconds_squared,
        }
    }
}

impl Distribution for Empirical {
    fn sample(&self, _at: Duration, rng: &mut dyn Rng) -> Duration {
        self.samples[rng.random_range(0..self.samples.len())]
    }

    fn mean(&self, _at: Duration) -> Duration {
        self.mean
    }

    /// Returns the population variance in seconds squared.
    ///
    /// # Panics
    /// Panics if the variance exceeds the range representable by `Duration`.
    fn variance(&self, _at: Duration) -> Duration {
        Duration::try_from_secs_f64(self.variance_seconds_squared)
            .expect("empirical variance exceeds the Duration range")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn repeated_observations_keep_their_weight() {
        let short = Duration::from_secs(10);
        let long = Duration::from_secs(16);
        let distribution = Empirical::from_samples(vec![short, short, long]);
        let mut rng = StdRng::seed_from_u64(42);
        let draws = distribution.sample_n_at_t0(600, &mut rng);

        assert!(draws.iter().all(|&draw| draw == short || draw == long));
        let short_draws = draws.iter().filter(|&&draw| draw == short).count();
        assert!((350..=450).contains(&short_draws));
        assert_eq!(distribution.mean_at_t0(), Duration::from_secs(12));
        assert_eq!(distribution.variance_at_t0(), Duration::from_secs(8));
    }

    #[test]
    fn retains_variance_between_large_durations() {
        let latest = Duration::MAX;
        let earlier = latest - Duration::from_secs(2);
        let distribution = Empirical::from_samples(vec![earlier, latest]);

        assert_eq!(distribution.mean_at_t0(), latest - Duration::from_secs(1));
        assert_eq!(distribution.variance_at_t0(), Duration::from_secs(1));
    }

    #[test]
    #[should_panic(expected = "Empirical requires at least one sample")]
    fn rejects_empty_input() {
        Empirical::from_samples(Vec::new());
    }
}
