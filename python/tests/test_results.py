import csv
import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from opencct import Agent, Call, Constant, SimulationResult, simulate


def staffing_run(cutoff: float = 4) -> SimulationResult:
    return simulate(
        arrival_distributions=(Constant(1),),
        agents_per_type=(0, 1),
        service_distributions=((None,), (Constant(4),)),
        cutoff=cutoff,
    )


class SimulationResultTests(unittest.TestCase):
    def test_completed_and_waiting_calls_and_final_agents(self) -> None:
        result = staffing_run()
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(
            (result.served, result.waiting, result.average_wait_seconds), (1, 2, 0.0)
        )

        calls = result.calls
        self.assertEqual([call.id for call in calls], [0, 1, 2])
        first, second, _ = calls
        self.assertIsInstance(first, Call)
        self.assertEqual(first.call_type, 0)
        self.assertEqual(first.arrival_time, timedelta(seconds=1))
        self.assertEqual(first.service_start_time, timedelta(seconds=1))
        self.assertEqual(first.service_end_time, timedelta(seconds=5))
        self.assertEqual(first.assigned_agent_id, 0)
        self.assertEqual(first.wait_time, timedelta(0))
        self.assertEqual(first.service_duration, timedelta(seconds=4))
        self.assertEqual(first.total_time, timedelta(seconds=4))

        self.assertEqual(second.arrival_time, timedelta(seconds=2))
        self.assertIsNone(second.service_start_time)
        self.assertIsNone(second.service_end_time)
        self.assertIsNone(second.assigned_agent_id)
        self.assertIsNone(second.wait_time)
        self.assertIsNone(second.service_duration)
        self.assertIsNone(second.total_time)

        (agent,) = result.agents
        self.assertIsInstance(agent, Agent)
        self.assertEqual((agent.id, agent.agent_type), (0, 1))
        self.assertTrue(agent.is_idle)
        self.assertFalse(agent.is_busy)
        self.assertIsNone(agent.current_call)
        self.assertEqual(agent.idle_since, timedelta(seconds=5))

    def test_columns_have_export_fields_and_missing_values(self) -> None:
        self.assertEqual(
            staffing_run().to_columns(),
            {
                "call_id": [0, 1, 2],
                "call_type": [0, 0, 0],
                "arrival_time_seconds": [1.0, 2.0, 3.0],
                "service_start_time_seconds": [1.0, None, None],
                "service_end_time_seconds": [5.0, None, None],
                "assigned_agent_id": [0, None, None],
                "assigned_agent_type": [1, None, None],
            },
        )

    def test_empty_columns_keep_the_same_fields(self) -> None:
        empty_result = staffing_run(cutoff=1)
        self.assertEqual(empty_result.calls, [])
        self.assertEqual(
            empty_result.to_columns(),
            {name: [] for name in staffing_run().to_columns()},
        )

    def test_columns_keep_submicrosecond_timings(self) -> None:
        result = simulate(
            arrival_distributions=(Constant(0.5e-6),),
            agents_per_type=(1,),
            service_distributions=((Constant(0),),),
            cutoff=timedelta(microseconds=1),
        )
        self.assertEqual(result.to_columns()["arrival_time_seconds"], [0.5e-6])

    def test_csv_and_json_match_columns_and_refuse_to_overwrite(self) -> None:
        result = staffing_run()
        columns = result.to_columns()
        expected = [
            dict(zip(columns, values, strict=True))
            for values in zip(*columns.values(), strict=True)
        ]
        with TemporaryDirectory() as directory:
            csv_path = Path(directory) / "calls.csv"
            json_path = Path(directory) / "calls.json"
            result.write_to_csv_file(csv_path, separator=";")
            result.write_to_json_file(str(json_path))
            csv_text = csv_path.read_text(encoding="utf-8")
            json_text = json_path.read_text(encoding="utf-8")
            self.assertEqual(json.loads(json_text), expected)

            reader = csv.DictReader(csv_text.splitlines(), delimiter=";")
            self.assertEqual(reader.fieldnames, list(columns))
            rows = list(reader)
            self.assertEqual(len(rows), len(expected))
            for row, record in zip(rows, expected, strict=True):
                for field, value in record.items():
                    if value is None:
                        self.assertEqual(row[field], "")
                    else:
                        self.assertEqual(float(row[field]), value)

            with self.assertRaises(FileExistsError):
                result.write_to_csv_file(csv_path)
            with self.assertRaises(FileExistsError):
                result.write_to_json_file(json_path)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), csv_text)
            self.assertEqual(json_path.read_text(encoding="utf-8"), json_text)
