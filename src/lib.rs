//! OpenCCT is a discrete-event simulator for call centers. Model different call
//! types, agent skill groups, arrival intervals, and service durations.
//!
//! # Run a simulation
//!
//! In an application, add `opencct` and `rand` 0.10 as dependencies. This example
//! uses one call type and one agent. The service matrix has one row per agent
//! group and one column per call type. Use `None` for incompatible pairs.
//!
//! ```
//! use opencct::distributions::Constant;
//! use opencct::simulation::{acd::FifoLongestIdleAcd, simulator::simulate};
//! use rand::{SeedableRng, rngs::StdRng};
//! use std::time::Duration;
//!
//! let arrivals = Constant::new(Duration::from_secs(2));
//! let service = Constant::new(Duration::from_secs(3));
//! let mut rng = StdRng::seed_from_u64(42);
//!
//! let result = simulate(
//!     &[&arrivals],
//!     &[1],
//!     &[&[Some(&service)]],
//!     &FifoLongestIdleAcd::new(),
//!     &mut rng,
//!     Duration::from_secs(7),
//! );
//!
//! let calls = result.calls();
//! assert_eq!(calls.len(), 3);
//! assert_eq!(calls[1].wait_time(), Some(Duration::from_secs(1)));
//! assert_eq!(calls[1].service_end_time(), Some(Duration::from_secs(8)));
//! assert_eq!(calls[2].service_start_time(), None);
//! ```
//!
//! Arrivals and service starts occur strictly before the cutoff. Calls in
//! service can finish afterward, and calls still waiting appear in the result.
//!
//! Browse the available [distributions] to model variable durations. A
//! [`SimulationResult`](simulation::simulator::SimulationResult) contains the
//! calls and final agent states, and can write call records to CSV or JSON.

/// The numeric type used throughout opencct.
///
/// Currently set to `f64` for performance and precision.
/// Can be changed later if needed (e.g., `f32` or `Decimal`).
#[cfg(all(feature = "f32", not(feature = "f64")))]
pub type Float = f32;

/// The numeric type used throughout opencct.
///
/// Currently set to `f64` for performance and precision.
/// Can be changed later if needed (e.g., `f32` or `Decimal`).
#[cfg(feature = "f64")]
pub type Float = f64;

pub mod test_utils;

pub mod distributions;

pub mod time;
pub use time::TimeUnit;

pub mod math;

pub mod simulation;
