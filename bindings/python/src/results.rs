use std::{io, path::PathBuf, time::Duration};

use opencct::Float;
use opencct::simulation::{
    AgentId, AgentType, CallId, CallType, agent::Agent, call::Call, simulator::SimulationResult,
};
use pyo3::{
    exceptions::{PyOSError, PyValueError},
    prelude::*,
};

/// A call from a simulation. Times are elapsed from the start of the run.
#[pyclass(name = "Call", module = "opencct", frozen)]
struct PyCall(Call);

#[pymethods]
impl PyCall {
    #[getter]
    fn id(&self) -> CallId {
        self.0.id()
    }

    #[getter]
    fn call_type(&self) -> CallType {
        self.0.call_type()
    }

    #[getter]
    fn arrival_time(&self) -> Duration {
        self.0.arrival_time()
    }

    #[getter]
    fn service_start_time(&self) -> Option<Duration> {
        self.0.service_start_time()
    }

    #[getter]
    fn service_end_time(&self) -> Option<Duration> {
        self.0.service_end_time()
    }

    #[getter]
    fn assigned_agent_id(&self) -> Option<AgentId> {
        self.0.assigned_agent_id()
    }

    #[getter]
    fn wait_time(&self) -> Option<Duration> {
        self.0.wait_time()
    }

    #[getter]
    fn service_duration(&self) -> Option<Duration> {
        self.0.service_duration()
    }

    #[getter]
    fn total_time(&self) -> Option<Duration> {
        self.0.total_time()
    }
}

/// The final state of an agent in a simulation.
#[pyclass(name = "Agent", module = "opencct", frozen)]
struct PyAgent(Agent);

#[pymethods]
impl PyAgent {
    #[getter]
    fn id(&self) -> AgentId {
        self.0.id()
    }

    #[getter]
    fn agent_type(&self) -> AgentType {
        self.0.agent_type()
    }

    #[getter]
    fn current_call(&self) -> Option<CallId> {
        self.0.current_call()
    }

    #[getter]
    fn idle_since(&self) -> Option<Duration> {
        self.0.idle_since()
    }

    #[getter]
    fn is_idle(&self) -> bool {
        self.0.is_idle()
    }

    #[getter]
    fn is_busy(&self) -> bool {
        self.0.is_busy()
    }
}

#[derive(IntoPyObject)]
struct CallColumns {
    call_id: Vec<CallId>,
    call_type: Vec<CallType>,
    arrival_time_seconds: Vec<Float>,
    service_start_time_seconds: Vec<Option<Float>>,
    service_end_time_seconds: Vec<Option<Float>>,
    assigned_agent_id: Vec<Option<AgentId>>,
    assigned_agent_type: Vec<Option<AgentType>>,
}

/// All arrivals and final agent states from a simulation run.
#[pyclass(name = "SimulationResult", module = "opencct", frozen)]
pub(super) struct PySimulationResult {
    result: SimulationResult,
    #[pyo3(get)]
    served: usize,
    #[pyo3(get)]
    waiting: usize,
    #[pyo3(get)]
    average_wait_seconds: Option<f64>,
}

impl PySimulationResult {
    pub(super) fn new(result: SimulationResult) -> Self {
        let mut served = 0;
        let mut wait_seconds = 0.0;
        for wait in result.calls().iter().filter_map(Call::wait_time) {
            served += 1;
            wait_seconds += wait.as_secs_f64();
        }
        let waiting = result.calls().len() - served;
        let average_wait_seconds = (served > 0).then(|| wait_seconds / served as f64);
        Self {
            result,
            served,
            waiting,
            average_wait_seconds,
        }
    }
}

#[pymethods]
impl PySimulationResult {
    /// All calls that arrived before the cutoff, including those still waiting.
    #[getter]
    fn calls(&self) -> Vec<PyCall> {
        self.result.calls().iter().cloned().map(PyCall).collect()
    }

    /// The agents in ID order, after all started calls have finished.
    #[getter]
    fn agents(&self) -> Vec<PyAgent> {
        self.result.agents().iter().cloned().map(PyAgent).collect()
    }

    /// Return the call export columns as lists, using seconds and None for missing values.
    fn to_columns(&self, py: Python<'_>) -> CallColumns {
        py.detach(|| {
            let count = self.result.calls().len();
            let mut columns = CallColumns {
                call_id: Vec::with_capacity(count),
                call_type: Vec::with_capacity(count),
                arrival_time_seconds: Vec::with_capacity(count),
                service_start_time_seconds: Vec::with_capacity(count),
                service_end_time_seconds: Vec::with_capacity(count),
                assigned_agent_id: Vec::with_capacity(count),
                assigned_agent_type: Vec::with_capacity(count),
            };
            for record in self.result.call_records() {
                columns.call_id.push(record.call_id);
                columns.call_type.push(record.call_type);
                columns
                    .arrival_time_seconds
                    .push(record.arrival_time_seconds);
                columns
                    .service_start_time_seconds
                    .push(record.service_start_time_seconds);
                columns
                    .service_end_time_seconds
                    .push(record.service_end_time_seconds);
                columns.assigned_agent_id.push(record.assigned_agent_id);
                columns.assigned_agent_type.push(record.assigned_agent_type);
            }
            columns
        })
    }

    /// Export call records to a new CSV file. The default separator is a comma.
    #[pyo3(signature = (file_path, separator=None))]
    fn write_to_csv_file(
        &self,
        py: Python<'_>,
        file_path: PathBuf,
        separator: Option<char>,
    ) -> PyResult<()> {
        py.detach(|| {
            self.result
                .write_to_csv_file(file_path, separator)
                .map_err(export_error)
        })
    }

    /// Export call records to a new JSON file.
    fn write_to_json_file(&self, py: Python<'_>, file_path: PathBuf) -> PyResult<()> {
        py.detach(|| {
            self.result
                .write_to_json_file(file_path)
                .map_err(export_error)
        })
    }
}

fn export_error(error: Box<dyn std::error::Error>) -> PyErr {
    match error.downcast::<io::Error>() {
        Ok(error) if error.kind() == io::ErrorKind::InvalidInput => {
            PyValueError::new_err(error.to_string())
        }
        Ok(error) => (*error).into(),
        Err(error) => PyOSError::new_err(error.to_string()),
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCall>()?;
    module.add_class::<PyAgent>()?;
    module.add_class::<PySimulationResult>()?;
    Ok(())
}
