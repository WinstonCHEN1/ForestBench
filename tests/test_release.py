from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from forest_bench.bench_evaluator import BenchmarkEvaluator
from forest_bench.trace_io import validate_trace_record
from forest_bench.validate_release import validate

class ReleaseTests(unittest.TestCase):

    def test_release_integrity(self):
        stats = validate(ROOT / 'data/forestbench.jsonl', ROOT / 'data/reference_forests')
        self.assertEqual(stats['tasks'], 844)
        self.assertEqual(stats['reference_forests'], 844)
        self.assertFalse(stats['errors'])

    def test_example_schema(self):
        records = [json.loads(line) for line in (ROOT / 'examples/predictions.jsonl').read_text().splitlines()]
        for record in records:
            self.assertEqual(validate_trace_record(record), [])

    def test_smoke_evaluation(self):
        record = json.loads((ROOT / 'examples/predictions.jsonl').read_text().splitlines()[0])
        evaluator = BenchmarkEvaluator(reference_graph_dir=str(ROOT / 'data/reference_forests'), source_jsonl=str(ROOT / 'data/forestbench.jsonl'))
        result = evaluator.evaluate_trace(record)
        self.assertTrue(result['correct'])
        self.assertGreaterEqual(result['forest_match_score'], 0.0)
        self.assertLessEqual(result['forest_match_score'], 1.0)
if __name__ == '__main__':
    unittest.main()
