from __future__ import annotations
import json
from pathlib import Path
from typing import Iterator
REQUIRED_KEYS = {'task_id', 'system', 'final_answer', 'trace'}
EVENT_TYPES = {'agent_message', 'tool_call', 'decision'}

def validate_trace_record(record: dict) -> list[str]:
    errors = []
    for key in REQUIRED_KEYS:
        if key not in record:
            errors.append(f"Missing required field: '{key}'")
    trace = record.get('trace')
    if trace is not None and (not isinstance(trace, list)):
        errors.append(f"'trace' must be a list, got {type(trace).__name__}")
    elif trace:
        for index, event in enumerate(trace):
            if not isinstance(event, dict):
                errors.append(f'trace[{index}] must be an object')
                continue
            if event.get('type') not in EVENT_TYPES:
                errors.append(f'trace[{index}].type must be one of {sorted(EVENT_TYPES)}')
            if 'agent' not in event:
                errors.append(f"trace[{index}] missing 'agent' field")
    return errors

def iter_traces_from_jsonl(path: str) -> Iterator[tuple[int, dict]]:
    with open(path, encoding='utf-8') as handle:
        for index, line in enumerate(handle):
            if line.strip():
                yield (index, json.loads(line))

def iter_traces_from_dir(path: str) -> Iterator[tuple[str, int, dict]]:
    root = Path(path)
    for task_dir in sorted(root.iterdir()):
        if not task_dir.is_dir():
            continue
        for run_file in sorted(task_dir.glob('run_*.jsonl')):
            run_index = int(run_file.stem.split('_')[1])
            with run_file.open(encoding='utf-8') as handle:
                record = json.loads(handle.readline())
            yield (task_dir.name, run_index, record)
