# Python quickstart

Simulate one agent receiving a call every two seconds. Each call takes three seconds to serve, so a queue starts to build.

## Install

OpenCCT supports Python 3.11 and later.

```sh
python -m pip install opencct
```

## Run the simulation

Save this example as `quickstart.py`. Each row of `service_distributions` represents an agent group, and each column represents a call type. Use `None` if an agent group cannot serve a call type.

```python
from datetime import timedelta

from opencct import Constant, simulate

result = simulate(
    arrival_distributions=(Constant(timedelta(seconds=2)),),
    agents_per_type=(1,),
    service_distributions=((Constant(timedelta(seconds=3)),),),
    cutoff=timedelta(seconds=7),
    seed=42,
)

print(result.served, result.waiting, result.average_wait_seconds)
```

Run the script with the same Python environment where you installed OpenCCT.

```sh
python quickstart.py
```

The result is `2 1 0.5`. Two calls are served, one is still waiting at the cutoff, and the served calls waited half a second on average.

## Inspect individual calls

Add these lines to the script to inspect the second and third arrivals.

```python
second = result.calls[1]
waiting = result.calls[2]
print(second.wait_time)  # 0:00:01
print(second.service_end_time)  # 0:00:08
print(waiting.service_start_time)  # None
```

The cutoff applies to arrivals and service starts. The second call starts at second five and finishes at second eight. The third call is still waiting at the seven-second cutoff.

## Export or analyze the calls

Each export creates a new file.

```python
result.write_to_csv_file("calls.csv")
result.write_to_json_file("calls.json")
```

`to_columns()` returns the same call fields as the file exports, with elapsed times in seconds and `None` for missing values. Install `pandas` or `polars` in the same Python environment to use the corresponding example.

```python
import pandas as pd

calls = pd.DataFrame(result.to_columns())
```

```python
import polars as pl

calls = pl.DataFrame(result.to_columns())
```
