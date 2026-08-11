from __future__ import annotations
import json
from pathlib import Path
from .graph_model import CollabGraph

def load_forest(root: str, task_id: str, system: str | None=None) -> list[CollabGraph]:
    task_dir = Path(root) / task_id
    index_path = task_dir / (f'forest_index_{system}.json' if system else 'forest_index.json')
    if not index_path.exists() and system:
        index_path = task_dir / 'forest_index.json'
    index = json.loads(index_path.read_text(encoding='utf-8'))
    graphs = []
    for tree in index.get('trees', []):
        graph_path = task_dir / Path(tree.get('graph_path', '')).name
        if graph_path.exists():
            graphs.append(CollabGraph.load(str(graph_path)))
    return graphs
