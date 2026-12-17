//! Composite distribution

use rand::Rng;
use std::{ops::Deref, time::Duration};

use super::Distribution;

/// A single entry in a [Composite] distribution.
/// Associates a lower bound in simulation time with a probability distribution.
pub struct CompositeEntry {
    /// The lower bound time at which this distribution becomes active.
    pub lower_bound: Duration,
    /// The distribution active starting at this lower bound.
    pub distribution: Box<dyn Distribution>,
}

/// A composite distribution.
///
/// The [Composite] distribution allows combining multiple probability
/// distributions into one, with each distribution being active only after
/// a specified lower bound of simulation time. This is useful when different
/// time intervals in a simulation should follow different statistical behaviors.
///
/// Each sample uses the distribution active at the time of the draw. At
/// exactly `lower_bound`, that distribution becomes active.
///
/// # Example
/// ```
/// use std::time::Duration;
/// use rand::{rngs::StdRng, SeedableRng};
/// use opencct::distributions::{Distribution, Composite, CompositeEntry, Uniform, Triangular, Exponential};
/// use opencct::time::TimeUnit;
///
/// // Create a composite distribution:
/// // - Uniform between 1–2s until t=10
/// // - Triangular between 2–5s with mode 3s until t=20
/// // - Exponential with mean 1s after t=20
/// let composite = Composite::new(vec![
///     CompositeEntry {
///         lower_bound: Duration::from_secs(0),
///         distribution: Box::new(Uniform::new(1.0, 2.0, TimeUnit::Seconds)),
///     },
///     CompositeEntry {
///         lower_bound: Duration::from_secs(10),
///         distribution: Box::new(Triangular::new(2.0, 5.0, 3.0, TimeUnit::Seconds)),
///     },
///     CompositeEntry {
///         lower_bound: Duration::from_secs(20),
///         distribution: Box::new(Exponential::new(1.0, TimeUnit::Seconds)),
///     },
/// ]);
///
/// let mut rng = StdRng::seed_from_u64(42);
///
/// // Sample at different times
/// let sample_5  = composite.sample(Duration::from_secs(5),  &mut rng);
/// let sample_15 = composite.sample(Duration::from_secs(15), &mut rng);
/// let sample_25 = composite.sample(Duration::from_secs(25), &mut rng);
///
/// println!("Sample at 5s:  {:?}", sample_5);
/// println!("Sample at 15s: {:?}", sample_15);
/// println!("Sample at 25s: {:?}", sample_25);
/// ```
///
/// # Panics
/// Panics if:
/// - `distributions` is empty
/// - `distributions` is not sorted by strictly ascending `lower_bound`
pub struct Composite<D = Box<dyn Distribution>> {
    distributions: Vec<(Duration, D)>,
}

impl Composite {
    /// Create a new [Composite] distribution.
    /// # Arguments
    /// * `distributions` - The distributions and time bounds that make up the composite
    /// # Returns
    /// A new [Composite]
    /// # Panic
    /// Panics if:
    /// - `distributions` is empty
    /// - `distributions` is not sorted by strictly ascending `lower_bound`
    pub fn new(distributions: Vec<CompositeEntry>) -> Self {
        Self::from_schedule(
            distributions
                .into_iter()
                .map(|entry| (entry.lower_bound, entry.distribution))
                .collect(),
        )
    }
}

impl<D: Deref> Composite<D>
where
    D::Target: Distribution,
{
    /// Create a composite from (lower bound, distribution) pairs.
    /// This accepts distribution pointers such as `Box` or `Arc`.
    ///
    /// # Panics
    /// Panics if there are no entries or their lower bounds are not strictly ascending.
    pub fn from_schedule(distributions: Vec<(Duration, D)>) -> Self {
        assert!(
            !distributions.is_empty(),
            "There are no distributions in the slice!"
        );
        assert!(
            distributions.windows(2).all(|w| w[0].0 < w[1].0),
            "The distributions slice is not sorted by ascending lower_bound or a given lower_bound is duplicated",
        );
        Self { distributions }
    }

    /// Get a reference to the active distribution at time `at`.
    fn get_distribution(&self, at: Duration) -> &D::Target {
        let idx = match self
            .distributions
            .binary_search_by_key(&at, |&(lower_bound, _)| lower_bound)
        {
            Ok(i) => i,
            Err(i) => i
                .checked_sub(1)
                .expect("time is before the first lower bound"),
        };
        &self.distributions[idx].1
    }
}

impl<D: Deref> Distribution for Composite<D>
where
    D::Target: Distribution,
{
    fn sample(&self, at: Duration, rng: &mut dyn Rng) -> Duration {
        self.get_distribution(at).sample(at, rng)
    }

    fn mean(&self, at: Duration) -> Duration {
        self.get_distribution(at).mean(at)
    }

    fn variance(&self, at: Duration) -> Duration {
        self.get_distribution(at).variance(at)
    }
}

#[cfg(test)]
mod composite_tests {
    use super::*;
    use crate::Float;
    use crate::distributions::{
        Constant, exponential::Exponential, triangular::Triangular, uniform::Uniform,
    };
    use crate::test_utils::{BasicStatistics, assert_close};
    use crate::time::TimeUnit;
    use rand::{SeedableRng, rngs::StdRng};

    fn create_test_composite() -> Composite {
        let distributions = vec![
            CompositeEntry {
                lower_bound: Duration::from_secs(0),
                distribution: Box::new(Uniform::new(1.0, 2.0, TimeUnit::Seconds)),
            },
            CompositeEntry {
                lower_bound: Duration::from_secs(10),
                distribution: Box::new(Triangular::new(2.0, 5.0, 3.0, TimeUnit::Millis)),
            },
            CompositeEntry {
                lower_bound: Duration::from_secs(20),
                distribution: Box::new(Exponential::new(1.0, TimeUnit::Minutes)),
            },
        ];

        Composite::new(distributions)
    }

    #[test]
    #[should_panic]
    fn panics_on_empty_distributions() {
        let _ = Composite::new(vec![]);
    }

    #[test]
    #[should_panic]
    fn constructor_panics_on_unsorted_lower_bounds() {
        let _ = Composite::new(vec![
            CompositeEntry {
                lower_bound: Duration::from_secs(10),
                distribution: Box::new(Uniform::new(1.0, 2.0, TimeUnit::Seconds)),
            },
            CompositeEntry {
                lower_bound: Duration::from_secs(5),
                distribution: Box::new(Uniform::new(1.0, 2.0, TimeUnit::Seconds)),
            },
        ]);
    }

    #[test]
    fn switches_distributions_at_the_lower_bound() {
        let boundary = Duration::from_secs(10);
        let before = Duration::from_secs(2);
        let after = Duration::from_secs(5);
        let composite = Composite::new(vec![
            CompositeEntry {
                lower_bound: Duration::ZERO,
                distribution: Box::new(Constant::new(before)),
            },
            CompositeEntry {
                lower_bound: boundary,
                distribution: Box::new(Constant::new(after)),
            },
        ]);
        let mut rng = StdRng::seed_from_u64(42);

        for (at, expected) in [
            (boundary - Duration::from_nanos(1), before),
            (boundary, after),
            (boundary + Duration::from_nanos(1), after),
        ] {
            assert_eq!(composite.sample(at, &mut rng), expected);
            assert_eq!(composite.mean(at), expected);
        }
    }

    #[test]
    #[ignore]
    fn sampling_matches_theoretical_mean_and_variance() {
        let composite = create_test_composite();
        let mut rng = StdRng::seed_from_u64(12345);

        fn check_distribution(
            composite: &Composite,
            at: Duration,
            rng: &mut StdRng,
            n: usize,
            tol: Float,
        ) {
            // Draw samples
            let samples = composite.sample_n(n, at, rng);

            // Compute empirical stats
            let stats = BasicStatistics::compute(&samples);

            // Assertions with relative tolerance
            assert_close(
                stats.mean(),
                composite.mean(at),
                tol,
                &format!("mean at {:?}", at),
            );
            assert_close(
                stats.variance(),
                composite.variance(at),
                tol,
                &format!("variance at {:?}", at),
            );
        }

        let n = 500_000;
        let tol = 0.05; // allow 5% relative error

        // At 5s → Uniform(1–2s)
        check_distribution(&composite, Duration::from_secs(5), &mut rng, n, tol);

        // At 15s → Triangular(2–5ms, mode=3ms)
        check_distribution(&composite, Duration::from_secs(15), &mut rng, n, tol);

        // At 25s → Exponential(mean=1min)
        check_distribution(&composite, Duration::from_secs(25), &mut rng, n, tol);
    }
}
