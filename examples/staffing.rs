use opencct::TimeUnit;
use opencct::distributions::{Constant, Distribution, Exponential};
use opencct::simulation::{acd::FifoLongestIdleAcd, simulator::simulate};
use rand::{SeedableRng, rngs::StdRng};
use std::time::Duration;

fn main() {
    let cutoff = Duration::from_secs(60 * 60);
    let sales_arrivals = Exponential::new(60.0 / 31.0, TimeUnit::Minutes);
    let support_arrivals = Exponential::new(60.0 / 59.0, TimeUnit::Minutes);
    let arrivals: &[&dyn Distribution] = &[&sales_arrivals, &support_arrivals];

    let sales_service = Constant::new(Duration::from_secs(120));
    let support_service = Constant::new(Duration::from_secs(180));
    // Rows are agent groups (Sales-only, cross-trained). Columns are Sales and Support calls.
    let service_distributions: &[&[Option<&dyn Distribution>]] = &[
        &[Some(&sales_service), None],
        &[Some(&sales_service), Some(&support_service)],
    ];
    let routing = FifoLongestIdleAcd::new();

    for cross_trained in [2, 4] {
        // Fixed service times consume no random draws, so both plans see the same arrivals.
        let mut rng = StdRng::seed_from_u64(42);
        let result = simulate(
            arrivals,
            &[4, cross_trained],
            service_distributions,
            &routing,
            &mut rng,
            cutoff,
        );

        let mut served = 0;
        let mut wait_seconds = 0.0;
        for wait in result.calls().iter().filter_map(|call| call.wait_time()) {
            served += 1;
            wait_seconds += wait.as_secs_f64();
        }
        let waiting = result.calls().len() - served;
        let average_wait = if served > 0 {
            format!("{:.1} s", wait_seconds / served as f64)
        } else {
            "n/a".to_owned()
        };
        println!(
            "4 Sales + {cross_trained} cross-trained: {served} served, {waiting} waiting, {average_wait} average wait"
        );
    }
}
