mod distributions;
mod results;

use distributions::{PyDistribution, extract_duration};
use opencct::simulation::{acd::FifoLongestIdleAcd, simulator::simulate};
use pyo3::{exceptions::PyValueError, prelude::*};
use rand::{SeedableRng, rngs::StdRng};
use results::PySimulationResult;
use std::time::Duration;

#[pyfunction(name = "simulate")]
#[pyo3(signature = (arrival_distributions, agents_per_type, service_distributions, cutoff, seed=None))]
fn simulate_model(
    py: Python<'_>,
    arrival_distributions: Vec<PyDistribution>,
    agents_per_type: Vec<u32>,
    service_distributions: Vec<Vec<Option<PyDistribution>>>,
    #[pyo3(from_py_with = extract_duration)] cutoff: Duration,
    seed: Option<u64>,
) -> PyResult<PySimulationResult> {
    let call_types = arrival_distributions.len();
    if call_types == 0 {
        return Err(PyValueError::new_err("At least one call type is required"));
    }
    let agent_count = agents_per_type
        .iter()
        .copied()
        .try_fold(0_u32, u32::checked_add)
        .ok_or_else(|| PyValueError::new_err("Total agent count exceeds u32"))?;
    if agent_count == 0 {
        return Err(PyValueError::new_err("At least one agent is required"));
    }
    if service_distributions.len() != agents_per_type.len()
        || service_distributions
            .iter()
            .any(|row| row.len() != call_types)
    {
        return Err(PyValueError::new_err(
            "service_distributions must have one row per agent type and one column per call type",
        ));
    }
    for call_type in 0..call_types {
        if !agents_per_type
            .iter()
            .zip(&service_distributions)
            .any(|(&count, row)| count > 0 && row[call_type].is_some())
        {
            return Err(PyValueError::new_err(format!(
                "Call type {call_type} requires a compatible agent"
            )));
        }
    }

    let max_delay = Duration::MAX - cutoff.saturating_sub(Duration::from_nanos(1));
    if arrival_distributions
        .iter()
        .chain(service_distributions.iter().flatten().flatten())
        .any(|distribution| distribution.max_sample > max_delay)
    {
        return Err(PyValueError::new_err(
            "A distribution's largest sample is too large for this simulation horizon",
        ));
    }
    if arrival_distributions
        .iter()
        .any(|distribution| !distribution.can_advance)
    {
        return Err(PyValueError::new_err(
            "Arrival distributions must advance time by at least one nanosecond",
        ));
    }

    Ok(py.detach(move || {
        let arrivals: Vec<_> = arrival_distributions
            .iter()
            .map(PyDistribution::as_distribution)
            .collect();
        let services: Vec<Vec<_>> = service_distributions
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| entry.as_ref().map(PyDistribution::as_distribution))
                    .collect()
            })
            .collect();
        let service_rows: Vec<_> = services.iter().map(Vec::as_slice).collect();
        let mut rng = seed.map_or_else(rand::make_rng, StdRng::seed_from_u64);
        let result = simulate(
            &arrivals,
            &agents_per_type,
            &service_rows,
            &FifoLongestIdleAcd::new(),
            &mut rng,
            cutoff,
        );

        PySimulationResult::new(result)
    }))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    distributions::register(module)?;
    results::register(module)?;
    module.add_function(wrap_pyfunction!(simulate_model, module)?)?;
    Ok(())
}
