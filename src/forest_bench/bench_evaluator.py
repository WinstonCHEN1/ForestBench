from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from .eval_registry import evaluate_task
from .forest_io import load_forest
from .forest_matcher import ForestMatcher
from .graph_model import TraceToGraph
from .trace_io import iter_traces_from_dir, iter_traces_from_jsonl, validate_trace_record

class BenchmarkEvaluator:

    def __init__(self, reference_graph_dir: str, source_jsonl: str | None=None, alpha: float=0.4, beta: float=0.4, gamma: float=0.2, min_sim_threshold: float=0.3, reference_system: str | None=None, correct_only: bool=True):
        self.reference_graph_dir = reference_graph_dir
        self.reference_system = reference_system
        self.correct_only = correct_only
        self.matcher = ForestMatcher(alpha, beta, gamma, min_sim_threshold)
        self.converter = TraceToGraph()
        self.forest_cache: dict[str, list] = {}
        self.gold_map = {}
        if source_jsonl:
            with open(source_jsonl, encoding='utf-8') as handle:
                for line in handle:
                    if line.strip():
                        item = json.loads(line)
                        self.gold_map[item['task_id']] = item

    def _reference_forest(self, task_id: str) -> list:
        if task_id not in self.forest_cache:
            graphs = load_forest(self.reference_graph_dir, task_id, self.reference_system)
            if self.correct_only:
                correct = [graph for graph in graphs if graph.correct is True]
                if correct:
                    graphs = correct
            self.forest_cache[task_id] = graphs
        return self.forest_cache[task_id]

    def evaluate_trace(self, record: dict, run_idx: int=0) -> dict[str, Any]:
        errors = validate_trace_record(record)
        if errors:
            raise ValueError('; '.join(errors))
        candidate = self.converter.convert(record, run_idx=run_idx)
        if candidate.task_id not in self.gold_map:
            correct = None
        else:
            correct = evaluate_task(self.gold_map[candidate.task_id], candidate.final_answer)
        candidate.correct = correct
        match = self.matcher.match(candidate, self._reference_forest(candidate.task_id))
        return {'task_id': candidate.task_id, 'system': candidate.system, 'model': candidate.model, 'run_idx': run_idx, 'correct': correct, 'token_cost': candidate.token_cost, 'forest_match_score': match['forest_match_score'], 'coverage': match['coverage'], 'best_similarity': match['best_similarity'], 'best_match_run_idx': match['best_match_run_idx'], 'n_reference_trees': match['n_reference_trees']}

    def evaluate(self, predictions: str, source_type: str='auto') -> list[dict[str, Any]]:
        if source_type == 'auto':
            source_type = 'dir' if Path(predictions).is_dir() else 'jsonl'
        results = []
        if source_type == 'dir':
            iterator = ((run_idx, record) for _, run_idx, record in iter_traces_from_dir(predictions))
        else:
            iterator = iter_traces_from_jsonl(predictions)
        for run_idx, record in iterator:
            results.append(self.evaluate_trace(record, run_idx))
        return results

def aggregate_system_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    correct = [result['correct'] for result in results if result['correct'] is not None]
    return {'n_traces': len(results), 'n_evaluated': len(correct), 'n_correct': sum((value is True for value in correct)), 'accuracy': round(sum((value is True for value in correct)) / len(correct), 4) if correct else None, 'avg_forest_match_score': round(sum((result['forest_match_score'] for result in results)) / len(results), 4), 'avg_coverage': round(sum((result['coverage'] for result in results)) / len(results), 4), 'avg_best_similarity': round(sum((result['best_similarity'] for result in results)) / len(results), 4), 'avg_token_cost': round(sum((result['token_cost'] for result in results)) / len(results), 1)}

def aggregate_all_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = defaultdict(list)
    for result in results:
        grouped[result['system']].append(result)
    return {system: aggregate_system_results(values) for system, values in grouped.items()}

def save_evaluation_report(results: list[dict[str, Any]], output_dir: str) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'eval_results.jsonl').open('w', encoding='utf-8') as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + '\n')
    summary = aggregate_all_results(results)
    (output / 'eval_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# ForestBench Evaluation', '', '| System | Traces | Accuracy | Forest Match | Coverage | Best Similarity | Avg Tokens |', '|---|---:|---:|---:|---:|---:|---:|']
    for system, values in sorted(summary.items()):
        accuracy = 'N/A' if values['accuracy'] is None else f"{values['accuracy']:.4f}"
        lines.append(f"| {system} | {values['n_traces']} | {accuracy} | {values['avg_forest_match_score']:.4f} | {values['avg_coverage']:.4f} | {values['avg_best_similarity']:.4f} | {values['avg_token_cost']:.1f} |")
    (output / 'eval_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary

def main(reference_graph_dir: str, candidate_source: str, output_dir: str, source_jsonl: str, source_type: str='auto', reference_system: str | None=None, correct_only: bool=True) -> list[dict[str, Any]]:
    evaluator = BenchmarkEvaluator(reference_graph_dir=reference_graph_dir, source_jsonl=source_jsonl, reference_system=reference_system, correct_only=correct_only)
    results = evaluator.evaluate(candidate_source, source_type)
    summary = save_evaluation_report(results, output_dir)
    for system, values in sorted(summary.items()):
        accuracy = 'N/A' if values['accuracy'] is None else f"{values['accuracy']:.4f}"
        print(f"{system}: accuracy={accuracy} forest_match={values['avg_forest_match_score']:.4f} coverage={values['avg_coverage']:.4f} best_similarity={values['avg_best_similarity']:.4f}")
    return results
