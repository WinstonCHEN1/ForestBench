# ForestBench

ForestBench is a benchmark for evaluating the final answers and collaboration traces of multi-agent systems.

Paper: [ForestBench: A Benchmark for Multi-Agent Collaboration](https://arxiv.org/abs/2608.08605)

## Dataset

The release contains **844 tasks** and one reference collaboration forest for each task.

| Dataset | Tasks |
|---|---:|
| MATH-500 | 249 |
| WideSearch | 200 |
| SWE-bench Verified | 133 |
| GPQA | 115 |
| GSM8K | 60 |
| MMLU | 48 |
| Terminal-Bench 2 | 39 |
| **Total** | **844** |

```text
data/
├── forestbench.jsonl
├── reference_forests/
└── checksums.sha256
```

Each line in `data/forestbench.jsonl` is a JSON object with the following fields:

```json
{
  "task_id": "mmlu_000",
  "query": "...",
  "gold_answer": "C",
  "eval_fn": "mmlu_match",
  "dataset": "mmlu",
  "metadata": {},
  "Depth": 5,
  "Width": 0.67,
  "Decomposability": 2.0,
  "MAS_appropriate": true
}
```

The task schema is available at `schemas/task.schema.json`.

## Installation

```bash
pip install -e .
```

## Prediction format

Predictions must be provided as JSONL, with one record per task run.

```json
{
  "task_id": "mmlu_000",
  "system": "my_system",
  "model": "my_model",
  "final_answer": "C",
  "token_cost": 1234,
  "trace": [
    {
      "type": "agent_message",
      "agent": "Solver",
      "to": "Reviewer",
      "content": "Proposed answer: C",
      "timestamp": 1.0
    },
    {
      "type": "decision",
      "agent": "Reviewer",
      "content": "Accept answer C",
      "timestamp": 2.0
    }
  ]
}
```

Supported event types are:

- `agent_message`
- `tool_call`
- `decision`

The prediction schema is available at `schemas/prediction.schema.json`.

A directory submission may use the following structure:

```text
predictions/
└── <task_id>/
    ├── run_000.jsonl
    └── run_001.jsonl
```

## Evaluation

Evaluate a JSONL submission:

```bash
python scripts/evaluate.py \
  --predictions path/to/predictions.jsonl \
  --output-dir outputs/my_system
```

Require coverage of all 844 tasks:

```bash
python scripts/evaluate.py \
  --predictions path/to/predictions.jsonl \
  --require-complete \
  --output-dir outputs/my_system
```

Evaluate a directory submission:

```bash
python scripts/evaluate.py \
  --predictions path/to/predictions/ \
  --source-type dir \
  --output-dir outputs/my_system
```

The evaluator produces:

```text
outputs/my_system/
├── eval_results.jsonl
├── eval_summary.json
└── eval_report.md
```

The reported metrics are:

| Metric | Description |
|---|---|
| `accuracy` | Final-answer accuracy. |
| `forest_match_score` | Rank-weighted similarity to the reference forest. |
| `coverage` | Fraction of reference trees matched above the similarity threshold. |
| `best_similarity` | Highest similarity to a reference tree. |
| `token_cost` | Submitted token usage. |

A minimal example is included at `examples/predictions.jsonl`.

## Validation

Validate the released dataset and reference forests:

```bash
python scripts/validate_release.py
```

Verify file checksums:

```bash
sha256sum -c data/checksums.sha256
```

## Python API

```python
from forest_bench import BenchmarkEvaluator


evaluator = BenchmarkEvaluator(
    reference_graph_dir="data/reference_forests",
    source_jsonl="data/forestbench.jsonl",
)

result = evaluator.evaluate_trace({
    "task_id": "mmlu_000",
    "system": "my_system",
    "model": "my_model",
    "final_answer": "C",
    "token_cost": 100,
    "trace": [
        {
            "type": "agent_message",
            "agent": "Solver",
            "to": "Reviewer",
            "content": "Proposed answer: C"
        }
    ]
})

print(result)
```
## Citation

```text
@article{chen2026forestbench,
  title={ForestBench: A Unified Graph Framework for Evaluating Multi-Agent Collaboration},
  author={Chen, Guo and Li, Ziwen and Li, Reed and Lu, Yu and Shi, Haibo and Xu, Bingbing and Huang, Junjie},
  journal={arXiv preprint arXiv:2608.08605},
  year={2026}
}
```

## License

This repository is released under the MIT License. See `LICENSE`.
