use std::{sync::Arc, time::Duration};

use opencct::TimeUnit;
use opencct::distributions::algorithms::{
    marsaglia_tsang::MarsagliaTsang, zignor::zignor_abs_bound,
};
use opencct::distributions::{
    Beta, Composite, Constant, Distribution, Empirical, Exponential, GammaErlang, LogNormal,
    Normal, Pareto, Triangular, Uniform, Weibull,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDelta};

const MIN_POSITIVE_DRAW: f64 = f64::EPSILON / 2.0;

fn duration_from_seconds(seconds: f64, field: &str) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds).map_err(|_| {
        PyValueError::new_err(format!(
            "{field} must be finite, nonnegative, and representable as a duration"
        ))
    })
}

pub(super) fn extract_duration(value: &Bound<'_, PyAny>) -> PyResult<Duration> {
    if value.is_instance_of::<PyDelta>() {
        return value.extract();
    }
    duration_from_seconds(value.extract()?, "duration")
}

fn positive(value: f64, field: &str) -> PyResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{field} must be finite and positive"
        )));
    }
    Ok(())
}

fn validate_location_and_scale(mu: f64, sigma: f64) -> PyResult<()> {
    if !mu.is_finite() {
        return Err(PyValueError::new_err("mu must be finite"));
    }
    positive(sigma, "sigma")
}

/// Time unit for a distribution's numeric parameters.
#[pyclass(
    name = "TimeUnit",
    module = "opencct",
    frozen,
    eq,
    from_py_object,
    rename_all = "SCREAMING_SNAKE_CASE"
)]
#[derive(Clone, Copy, PartialEq)]
enum PyTimeUnit {
    Days,
    Hours,
    Minutes,
    Seconds,
    Millis,
    Nanos,
}

impl From<PyTimeUnit> for TimeUnit {
    fn from(unit: PyTimeUnit) -> Self {
        match unit {
            PyTimeUnit::Days => Self::Days,
            PyTimeUnit::Hours => Self::Hours,
            PyTimeUnit::Minutes => Self::Minutes,
            PyTimeUnit::Seconds => Self::Seconds,
            PyTimeUnit::Millis => Self::Millis,
            PyTimeUnit::Nanos => Self::Nanos,
        }
    }
}

// Keep one native distribution per Python object, including empirical samples.
// Simulation inputs take an Arc clone so the event loop can run detached from Python.
#[pyclass(
    name = "_Distribution",
    module = "opencct._native",
    frozen,
    subclass,
    from_py_object
)]
#[derive(Clone)]
pub(super) struct PyDistribution {
    distribution: Arc<dyn Distribution + Send + Sync>,
    pub(super) max_sample: Duration,
    pub(super) can_advance: bool,
}

impl PyDistribution {
    fn new(distribution: impl Distribution + Send + Sync + 'static, max_sample: Duration) -> Self {
        Self {
            distribution: Arc::new(distribution),
            max_sample,
            can_advance: !max_sample.is_zero(),
        }
    }

    fn in_unit(
        distribution: impl Distribution + Send + Sync + 'static,
        max_sample: f64,
        unit: TimeUnit,
    ) -> PyResult<Self> {
        let bound = duration_from_seconds(max_sample * unit.factor(), "largest sample")?;
        Ok(Self::new(distribution, bound))
    }

    pub(super) fn as_distribution(&self) -> &dyn Distribution {
        self.distribution.as_ref()
    }

    fn with_mean_check(mut self) -> Self {
        self.can_advance &= !self.distribution.mean_at_t0().is_zero();
        self
    }
}

/// Schedule of (start time, distribution) pairs, beginning at time zero.
///
/// Start times are elapsed durations, as timedeltas or numeric seconds. Each
/// draw uses the distribution active at the time of the draw, including its
/// start time.
#[pyclass(name = "Composite", module = "opencct", frozen, extends = PyDistribution)]
struct PyComposite;

#[pymethods]
impl PyComposite {
    #[new]
    fn new(entries: Vec<(Bound<'_, PyAny>, PyDistribution)>) -> PyResult<PyClassInitializer<Self>> {
        if entries.is_empty() {
            return Err(PyValueError::new_err(
                "Composite requires at least one entry",
            ));
        }

        let mut schedule = Vec::with_capacity(entries.len());
        let mut previous = None;
        let mut max_sample = Duration::ZERO;
        let mut can_advance = true;
        for (lower_bound, distribution) in entries {
            let lower_bound = extract_duration(&lower_bound)?;
            match previous {
                None if !lower_bound.is_zero() => {
                    return Err(PyValueError::new_err("Composite must start at time zero"));
                }
                Some(start) if lower_bound <= start => {
                    return Err(PyValueError::new_err(
                        "Composite start times must be strictly increasing",
                    ));
                }
                _ => {}
            }

            previous = Some(lower_bound);
            max_sample = max_sample.max(distribution.max_sample);
            can_advance &= distribution.can_advance;
            schedule.push((lower_bound, distribution.distribution));
        }

        let distribution = PyDistribution {
            distribution: Arc::new(Composite::from_schedule(schedule)),
            max_sample,
            can_advance,
        };
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A fixed duration given as a timedelta or a number of seconds.
#[pyclass(name = "Constant", module = "opencct", frozen, extends = PyDistribution)]
struct PyConstant;

#[pymethods]
impl PyConstant {
    #[new]
    fn new(
        #[pyo3(from_py_with = extract_duration)] duration: Duration,
    ) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyDistribution::new(Constant::new(duration), duration))
            .add_subclass(Self)
    }
}

/// Observed durations sampled uniformly with replacement. Repeats retain their weight.
#[pyclass(name = "Empirical", module = "opencct", frozen, extends = PyDistribution)]
struct PyEmpirical;

#[pymethods]
impl PyEmpirical {
    #[new]
    fn new(samples: Vec<Bound<'_, PyAny>>) -> PyResult<PyClassInitializer<Self>> {
        let samples = samples
            .iter()
            .map(extract_duration)
            .collect::<PyResult<Vec<_>>>()?;
        let max_sample = samples
            .iter()
            .copied()
            .max()
            .ok_or_else(|| PyValueError::new_err("Empirical requires at least one sample"))?;
        let distribution = PyDistribution::new(Empirical::from_samples(samples), max_sample);
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// An exponential distribution with a rate per specified time unit.
#[pyclass(name = "Exponential", module = "opencct", frozen, extends = PyDistribution)]
struct PyExponential;

#[pymethods]
impl PyExponential {
    #[new]
    fn new(rate: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        positive(rate, "rate")?;
        let unit: TimeUnit = unit.into();
        let largest = -MIN_POSITIVE_DRAW.ln() / rate;
        let distribution =
            PyDistribution::in_unit(Exponential::new(rate, unit), largest, unit)?.with_mean_check();
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A uniform distribution between nonnegative bounds in the given unit.
#[pyclass(name = "Uniform", module = "opencct", frozen, extends = PyDistribution)]
struct PyUniform;

#[pymethods]
impl PyUniform {
    #[new]
    fn new(min: f64, max: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        if !(0.0 <= min && min <= max && max.is_finite()) {
            return Err(PyValueError::new_err(
                "Uniform requires 0 <= min <= finite max",
            ));
        }
        let unit: TimeUnit = unit.into();
        let distribution = PyDistribution::in_unit(Uniform::new(min, max, unit), max, unit)?;
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A normal distribution with location mu and standard deviation sigma. Negative draws become zero.
#[pyclass(name = "Normal", module = "opencct", frozen, extends = PyDistribution)]
struct PyNormal;

#[pymethods]
impl PyNormal {
    #[new]
    fn new(mu: f64, sigma: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        validate_location_and_scale(mu, sigma)?;
        let unit: TimeUnit = unit.into();
        let largest = (mu + sigma * zignor_abs_bound()).max(0.0);
        let distribution = PyDistribution::in_unit(Normal::new(mu, sigma, unit), largest, unit)?;
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A log-normal distribution with mu and sigma in log space.
#[pyclass(name = "LogNormal", module = "opencct", frozen, extends = PyDistribution)]
struct PyLogNormal;

#[pymethods]
impl PyLogNormal {
    #[new]
    fn new(mu: f64, sigma: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        validate_location_and_scale(mu, sigma)?;
        let unit: TimeUnit = unit.into();
        let largest = (mu + sigma * zignor_abs_bound()).exp();
        let distribution = PyDistribution::in_unit(LogNormal::new(mu, sigma, unit), largest, unit)?;
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A gamma distribution with shape alpha and scale theta. Integer shape gives an Erlang distribution.
#[pyclass(name = "GammaErlang", module = "opencct", frozen, extends = PyDistribution)]
struct PyGammaErlang;

#[pymethods]
impl PyGammaErlang {
    #[new]
    fn new(alpha: f64, theta: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        positive(alpha, "alpha")?;
        positive(theta, "theta")?;
        let unit: TimeUnit = unit.into();
        let largest = MarsagliaTsang::setup(alpha).sample_bound(theta);
        let distribution =
            PyDistribution::in_unit(GammaErlang::new(alpha, theta, unit), largest, unit)?;
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A Weibull distribution with the given scale and shape.
#[pyclass(name = "Weibull", module = "opencct", frozen, extends = PyDistribution)]
struct PyWeibull;

#[pymethods]
impl PyWeibull {
    #[new]
    fn new(scale: f64, shape: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        positive(scale, "scale")?;
        positive(shape, "shape")?;
        let unit: TimeUnit = unit.into();
        let largest = scale * (-MIN_POSITIVE_DRAW.ln()).powf(1.0 / shape);
        let distribution =
            PyDistribution::in_unit(Weibull::new(scale, shape, unit), largest, unit)?;
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A triangular distribution with lower bound a, upper bound b, and mode c.
#[pyclass(name = "Triangular", module = "opencct", frozen, extends = PyDistribution)]
struct PyTriangular;

#[pymethods]
impl PyTriangular {
    #[new]
    fn new(a: f64, b: f64, c: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        if !(0.0 <= a && a <= c && c <= b && a < b && b.is_finite()) {
            return Err(PyValueError::new_err(
                "Triangular requires 0 <= a <= c <= finite b and a < b",
            ));
        }
        let unit: TimeUnit = unit.into();
        let distribution = PyDistribution::in_unit(Triangular::new(a, b, c, unit), b, unit)?;
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A Pareto distribution with minimum xm and shape alpha.
#[pyclass(name = "Pareto", module = "opencct", frozen, extends = PyDistribution)]
struct PyPareto;

#[pymethods]
impl PyPareto {
    #[new]
    fn new(xm: f64, alpha: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        positive(xm, "xm")?;
        positive(alpha, "alpha")?;
        let unit: TimeUnit = unit.into();
        let largest = xm / MIN_POSITIVE_DRAW.powf(1.0 / alpha);
        let distribution = PyDistribution::in_unit(Pareto::new(xm, alpha, unit), largest, unit)?;
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

/// A beta distribution between zero and one of the specified time unit.
#[pyclass(name = "Beta", module = "opencct", frozen, extends = PyDistribution)]
struct PyBeta;

#[pymethods]
impl PyBeta {
    #[new]
    fn new(alpha: f64, beta: f64, unit: PyTimeUnit) -> PyResult<PyClassInitializer<Self>> {
        positive(alpha, "alpha")?;
        positive(beta, "beta")?;
        let unit: TimeUnit = unit.into();
        let distribution =
            PyDistribution::in_unit(Beta::new(alpha, beta, unit), 1.0, unit)?.with_mean_check();
        Ok(PyClassInitializer::from(distribution).add_subclass(Self))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTimeUnit>()?;
    module.add_class::<PyDistribution>()?;
    module.add_class::<PyBeta>()?;
    module.add_class::<PyComposite>()?;
    module.add_class::<PyConstant>()?;
    module.add_class::<PyEmpirical>()?;
    module.add_class::<PyExponential>()?;
    module.add_class::<PyGammaErlang>()?;
    module.add_class::<PyLogNormal>()?;
    module.add_class::<PyNormal>()?;
    module.add_class::<PyPareto>()?;
    module.add_class::<PyTriangular>()?;
    module.add_class::<PyUniform>()?;
    module.add_class::<PyWeibull>()?;
    Ok(())
}
