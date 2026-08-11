from __future__ import annotations
import argparse
import collections
import json
from pathlib import Path
REQUIRED_TASK_KEYS = {'task_id', 'query', 'gold_answer', 'eval_fn', 'dataset', 'metadata', 'Depth', 'Width', 'Decomposability', 'MAS_appropriate'}
SUPPORTED_EVAL_FNS = {'mmlu_match', 'gsm8k_numeric', 'math_boxed_match', 'open_text_match'}

def validate(data_path: Path, forest_root: Path, expected_count: int=844) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    rows: list[dict] = []
    with data_path.open(encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f'{data_path}:{line_no}: invalid JSON: {exc}')
                continue
            missing = REQUIRED_TASK_KEYS - row.keys()
            if missing:
                errors.append(f'{data_path}:{line_no}: missing keys {sorted(missing)}')
            if not isinstance(row.get('task_id'), str) or not row.get('task_id'):
                errors.append(f'{data_path}:{line_no}: invalid task_id')
            if not isinstance(row.get('query'), str) or not row.get('query'):
                errors.append(f'{data_path}:{line_no}: query must be a non-empty string')
            if row.get('eval_fn') not in SUPPORTED_EVAL_FNS:
                errors.append(f"{data_path}:{line_no}: unsupported eval_fn={row.get('eval_fn')!r}")
            rows.append(row)
    ids = [row.get('task_id') for row in rows if row.get('task_id')]
    duplicate_ids = [tid for tid, n in collections.Counter(ids).items() if n > 1]
    if duplicate_ids:
        errors.append(f'duplicate task_ids: {duplicate_ids[:10]}')
    if len(rows) != expected_count:
        errors.append(f'expected {expected_count} tasks, found {len(rows)}')
    task_ids = set(ids)
    forest_ids = {p.name for p in forest_root.iterdir() if p.is_dir()}
    missing_forests = sorted(task_ids - forest_ids)
    extra_forests = sorted(forest_ids - task_ids)
    if missing_forests:
        errors.append(f'missing reference forests ({len(missing_forests)}): {missing_forests[:10]}')
    if extra_forests:
        errors.append(f'extra reference forests ({len(extra_forests)}): {extra_forests[:10]}')
    tree_count = 0
    correct_tree_count = 0
    for task_id in sorted(task_ids & forest_ids):
        task_dir = forest_root / task_id
        index_path = task_dir / 'forest_index.json'
        if not index_path.is_file():
            errors.append(f'{task_id}: missing forest_index.json')
            continue
        try:
            index = json.loads(index_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f'{task_id}: invalid forest_index.json: {exc}')
            continue
        if index.get('task_id') != task_id:
            errors.append(f"{task_id}: index task_id is {index.get('task_id')!r}")
        trees = index.get('trees')
        if not isinstance(trees, list) or not trees:
            errors.append(f'{task_id}: forest contains no trees')
            continue
        if index.get('n_trees') != len(trees):
            errors.append(f'{task_id}: n_trees does not match trees length')
        tree_count += len(trees)
        task_correct = 0
        for tree in trees:
            raw_path = str(tree.get('graph_path', ''))
            graph_path = task_dir / Path(raw_path).name
            if not graph_path.is_file():
                errors.append(f'{task_id}: missing graph {graph_path.name}')
                continue
            try:
                graph = json.loads(graph_path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f'{task_id}: invalid graph {graph_path.name}: {exc}')
                continue
            if graph.get('task_id') != task_id:
                errors.append(f"{task_id}: {graph_path.name} has task_id={graph.get('task_id')!r}")
            if tree.get('correct') is True:
                task_correct += 1
        correct_tree_count += task_correct
        if task_correct == 0:
            warnings.append(f'{task_id}: no tree marked correct; evaluator will use the full forest')
    stats = {'tasks': len(rows), 'unique_task_ids': len(task_ids), 'datasets': dict(sorted(collections.Counter((r.get('dataset') for r in rows)).items())), 'eval_functions': dict(sorted(collections.Counter((r.get('eval_fn') for r in rows)).items())), 'reference_forests': len(forest_ids), 'reference_trees': tree_count, 'correct_reference_trees': correct_tree_count, 'warnings': warnings, 'errors': errors}
    return stats

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='masbench-validate', description='Validate a MASbench release checkout')
    parser.add_argument('--data', default='data/forestbench.jsonl')
    parser.add_argument('--reference-forests', default='data/reference_forests')
    parser.add_argument('--expected-count', type=int, default=844)
    parser.add_argument('--json', action='store_true', help='Print machine-readable JSON')
    return parser

def main(argv: list[str] | None=None) -> int:
    args = build_parser().parse_args(argv)
    data_path = Path(args.data)
    forest_root = Path(args.reference_forests)
    if not data_path.is_file():
        raise SystemExit(f'data file not found: {data_path}')
    if not forest_root.is_dir():
        raise SystemExit(f'reference forest directory not found: {forest_root}')
    stats = validate(data_path, forest_root, args.expected_count)
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        print(f"Tasks: {stats['tasks']} ({stats['unique_task_ids']} unique)")
        print(f"Reference forests: {stats['reference_forests']}")
        print(f"Reference trees: {stats['reference_trees']} ({stats['correct_reference_trees']} correct)")
        print('Datasets: ' + ', '.join((f'{k}={v}' for k, v in stats['datasets'].items())))
        for warning in stats['warnings'][:20]:
            print(f'WARNING: {warning}')
        for error in stats['errors'][:50]:
            print(f'ERROR: {error}')
        print('VALID' if not stats['errors'] else 'INVALID')
    return 1 if stats['errors'] else 0
if __name__ == '__main__':
    raise SystemExit(main())
