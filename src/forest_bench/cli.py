from __future__ import annotations
import argparse
import json
from pathlib import Path
from .bench_evaluator import main as evaluate
from .trace_io import validate_trace_record

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='forestbench-evaluate')
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output-dir', default='outputs/evaluation')
    parser.add_argument('--data', default='data/forestbench.jsonl')
    parser.add_argument('--reference-forests', default='data/reference_forests')
    parser.add_argument('--source-type', choices=['auto', 'jsonl', 'dir'], default='auto')
    parser.add_argument('--require-complete', action='store_true')
    return parser

def load_task_ids(path: Path) -> set[str]:
    with path.open(encoding='utf-8') as handle:
        return {json.loads(line)['task_id'] for line in handle if line.strip()}

def preflight_jsonl(path: Path, task_ids: set[str], require_complete: bool) -> None:
    seen = set()
    errors = []
    with path.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f'line {line_number}: {exc}')
                continue
            errors.extend((f'line {line_number}: {error}' for error in validate_trace_record(record)))
            task_id = record.get('task_id')
            if task_id not in task_ids:
                errors.append(f'line {line_number}: unknown task_id={task_id!r}')
            else:
                seen.add(task_id)
    if require_complete:
        missing = sorted(task_ids - seen)
        if missing:
            errors.append(f'missing {len(missing)} task IDs, e.g. {missing[:10]}')
    if errors:
        raise SystemExit('Prediction validation failed:\n' + '\n'.join(errors[:30]))

def main(argv: list[str] | None=None) -> int:
    args = build_parser().parse_args(argv)
    data = Path(args.data)
    forests = Path(args.reference_forests)
    predictions = Path(args.predictions)
    for path in (data, forests, predictions):
        if not path.exists():
            raise SystemExit(f'Not found: {path}')
    task_ids = load_task_ids(data)
    source_type = args.source_type
    if source_type == 'auto':
        source_type = 'dir' if predictions.is_dir() else 'jsonl'
    if source_type == 'jsonl':
        preflight_jsonl(predictions, task_ids, args.require_complete)
    elif args.require_complete:
        present = {path.name for path in predictions.iterdir() if path.is_dir()}
        missing = sorted(task_ids - present)
        if missing:
            raise SystemExit(f'Missing {len(missing)} task directories, e.g. {missing[:10]}')
    evaluate(reference_graph_dir=str(forests), candidate_source=str(predictions), output_dir=args.output_dir, source_jsonl=str(data), source_type=source_type)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
