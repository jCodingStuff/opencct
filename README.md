# Open Call Center Toolkit

[![CI on dev](https://github.com/jCodingStuff/opencct/actions/workflows/ci.yml/badge.svg?branch=dev&event=push)](https://github.com/jCodingStuff/opencct/actions/workflows/ci.yml?query=branch%3Adev)
[![Rust coverage on dev](https://codecov.io/gh/jCodingStuff/opencct/branch/dev/graph/badge.svg?flag=rust)](https://app.codecov.io/gh/jCodingStuff/opencct/tree/dev)
[![Python docs on dev](https://app.readthedocs.org/projects/opencct/badge/?version=dev)](https://opencct.readthedocs.io/en/dev/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)

`opencct` is a discrete-event simulator for call centers with Rust and Python interfaces. It models multiple call types and agent skill groups, with configurable arrival and service time distributions. You can inspect individual calls and final agent states, or export the call records to CSV or JSON.

The library is under development and its API may change.

## Run a staffing comparison

Both examples simulate one hour of Sales and Support calls. Each plan has four Sales-only agents and either two or four cross-trained agents. The plans see the same seeded arrivals, with fixed service times of two minutes for Sales and three minutes for Support.

Run the [Rust example](examples/staffing.rs) from the repository root.

```sh
cargo run --example staffing
```

Run the [Python example](examples/staffing.py) from the same directory with Rust and `uv`.

```sh
uv run --no-project --python 3.12 --with-editable . --reinstall-package opencct python examples/staffing.py
```

Both commands produce the same results.

| Staffing | Served | Waiting at cutoff | Average wait among served calls |
| --- | ---: | ---: | ---: |
| 4 Sales + 2 cross-trained | 144 | 23 | 194.6 s |
| 4 Sales + 4 cross-trained | 167 | 0 | 34.1 s |

Calls that start service before the cutoff can finish afterward and count as served.

## Python API

Start with the [Python quickstart](https://opencct.readthedocs.io/en/dev/python/quickstart/) for a one-agent simulation and examples of inspecting and exporting results.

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
- Publication on PyPI
