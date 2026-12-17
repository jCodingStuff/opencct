//! Constant duration distribution.

use super::Distribution;
use rand::Rng;
use std::time::Duration;

/// A distribution that always returns the same duration.
///
/// Sampling consumes no randomness. Use a positive duration for interarrival
/// times so the simulation clock advances.
#[derive(Debug, Copy, Clone)]
pub struct Constant {
    duration: Duration,
}

impl Constant {
    /// Creates a distribution that returns `duration` for every sample.
    pub const fn new(duration: Duration) -> Self {
        Self { duration }
    }
}

impl Distribution for Constant {
    fn sample(&self, _at: Duration, _rng: &mut dyn Rng) -> Duration {
        self.duration
    }

    fn mean(&self, _at: Duration) -> Duration {
        self.duration
    }

    fn variance(&self, _at: Duration) -> Duration {
        Duration::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn returns_the_exact_duration_without_consuming_randomness() {
        let duration = Duration::new(1, 123_456_789);
        let constant = Constant::new(duration);
        let mut rng = StdRng::seed_from_u64(42);
        let mut original_rng = StdRng::seed_from_u64(42);

        assert_eq!(constant.sample_at_t0(&mut rng), duration);
        assert_eq!(constant.sample(Duration::from_secs(60), &mut rng), duration);
        assert_eq!(constant.mean_at_t0(), duration);
        assert_eq!(constant.variance_at_t0(), Duration::ZERO);
        assert_eq!(rng.next_u64(), original_rng.next_u64());
    }
}
