# Open Call Center Toolkit

[![PyPI](https://img.shields.io/pypi/v/opencct)](https://pypi.org/project/opencct/)
[![crates.io](https://img.shields.io/crates/v/opencct)](https://crates.io/crates/opencct)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/opencct?label=conda-forge)](https://anaconda.org/conda-forge/opencct)
[![CI](https://github.com/jCodingStuff/opencct/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/jCodingStuff/opencct/actions/workflows/ci.yml?query=branch%3Amain)
[![Rust coverage](https://codecov.io/gh/jCodingStuff/opencct/branch/main/graph/badge.svg?flag=rust)](https://app.codecov.io/gh/jCodingStuff/opencct/tree/main)
[![Python docs](https://img.shields.io/readthedocs/opencct/latest?label=Python%20docs)](https://opencct.readthedocs.io/en/latest/)
[![Rust docs](https://img.shields.io/docsrs/opencct?label=Rust%20docs)](https://docs.rs/opencct/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/jCodingStuff/opencct/blob/main/LICENSE)

`opencct` is a discrete-event simulator for call centers with Rust and Python interfaces. It models multiple call types and agent skill groups, with configurable arrival and service time distributions. You can inspect individual calls and final agent states, or export the call records to CSV or JSON.

The library is under development and its API may change.

## Install

Install OpenCCT in a Python 3.11 or newer environment.

```sh
python -m pip install opencct
```

To use OpenCCT in a Rust project, add the crate with Cargo.

```sh
cargo add opencct
```

[Python quickstart](https://opencct.readthedocs.io/en/latest/python/quickstart/) · [Rust API reference](https://docs.rs/opencct/)

## Run a staffing comparison

Both examples simulate one hour of Sales and Support calls. Each plan has four Sales-only agents and either two or four cross-trained agents. The plans see the same seeded arrivals, with fixed service times of two minutes for Sales and three minutes for Support.

Run the [Rust example](https://github.com/jCodingStuff/opencct/blob/main/examples/staffing.rs) from the repository root.

```sh
cargo run --example staffing
```

After installing the Python package, run the [Python example](https://github.com/jCodingStuff/opencct/blob/main/examples/staffing.py) from the repository root.

```sh
python examples/staffing.py
```

Both commands produce the same results.

| Staffing | Served | Waiting at cutoff | Average wait among served calls |
| --- | ---: | ---: | ---: |
| 4 Sales + 2 cross-trained | 144 | 23 | 194.6 s |
| 4 Sales + 4 cross-trained | 167 | 0 | 34.1 s |

Calls that start service before the cutoff can finish afterward and count as served.

## Python API

Start with the [Python quickstart](https://opencct.readthedocs.io/en/latest/python/quickstart/) for a one-agent simulation and examples of inspecting and exporting results.

Use `datetime.timedelta` for fixed durations and the simulation cutoff, or pass numeric seconds as a shortcut. Specify a `TimeUnit` for fitted parameters. For example, `Exponential(rate=2, unit=TimeUnit.MINUTES)` gives a mean interval of 30 seconds.

Python supports `Beta`, `Constant`, `Empirical`, `Exponential`, `GammaErlang`, `LogNormal`, `Normal`, `Pareto`, `Triangular`, `Uniform`, and `Weibull` for both arrivals and service. Use `Empirical(samples)` to draw from observed durations with replacement. Repeated observations retain their frequency, and each duration can be a `timedelta` or a number of seconds.

Use `Composite` when arrivals or service times change during the run. Pass pairs of elapsed start times and distributions, starting at zero and in strictly increasing order.

```python
from datetime import timedelta

from opencct import Composite, Exponential, TimeUnit

arrivals = Composite(
    [
        (timedelta(0), Exponential(rate=2, unit=TimeUnit.MINUTES)),
        (timedelta(hours=2), Exponential(rate=4, unit=TimeUnit.MINUTES)),
    ]
)
```

The second rate applies to intervals drawn at or after the two-hour mark. An interval drawn earlier can schedule an arrival after that mark using the first rate.

Python's `simulate()` returns a `SimulationResult` with `calls`, `agents`, and the summary fields used in the staffing example. Call and agent times are `timedelta` values at microsecond precision, with `None` for missing values. Use `result.write_to_csv_file(path)` or `result.write_to_json_file(path)` to export call records with the same fields as Rust.

To analyze calls in memory, pass `result.to_columns()` to `pandas.DataFrame` or `polars.DataFrame`. The columns use the export field names, elapsed seconds, and `None` for missing values. Install the dataframe library you plan to use.

## Roadmap

- Built-in service-level reporting and staffing optimization
- Caller abandonment
