from __future__ import annotations

from .graph_model import CollabGraph
from .role_map import resolve_role


def role_set(graph: CollabGraph) -> set[str]:
    return {
        resolve_role(agent_id, node.role)
        for agent_id, node in graph.nodes.items()
        if not agent_id.startswith("__tool__")
    }


def edge_set(graph: CollabGraph) -> set[tuple[str, str, str]]:
    roles = {
        agent_id: "__tool__" if agent_id.startswith("__tool__") else resolve_role(agent_id, node.role)
        for agent_id, node in graph.nodes.items()
    }
    return {
        (roles.get(edge.src, edge.src.lower()), roles.get(edge.dst, edge.dst.lower()), edge.edge_type)
        for edge in graph.edges
    }


def jaccard(left: set, right: set) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


def topology_similarity(left: CollabGraph, right: CollabGraph) -> float:
    def ratio(first: int, second: int) -> float:
        if first == 0 and second == 0:
            return 1.0
        return min(first, second) / max(first, second)

    return 0.5 * ratio(left.n_agents, right.n_agents) + 0.5 * ratio(left.n_edges, right.n_edges)


class ForestMatcher:
    def __init__(self, alpha: float = 0.4, beta: float = 0.4, gamma: float = 0.2, threshold: float = 0.3):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.threshold = threshold

    def similarity(self, candidate: CollabGraph, reference: CollabGraph) -> float:
        return (
            self.alpha * jaccard(role_set(candidate), role_set(reference))
            + self.beta * jaccard(edge_set(candidate), edge_set(reference))
            + self.gamma * topology_similarity(candidate, reference)
        )

    def match(self, candidate: CollabGraph, references: list[CollabGraph]) -> dict:
        if not references:
            return {
                "forest_match_score": 0.0,
                "coverage": 0.0,
                "best_similarity": 0.0,
                "best_match_run_idx": -1,
                "n_reference_trees": 0,
            }
        ranks = [reference.rank_score if reference.rank_score is not None else 1.0 for reference in references]
        maximum_rank = max(ranks) or 1.0
        similarities = [self.similarity(candidate, reference) for reference in references]
        weights = [rank / maximum_rank for rank in ranks]
        total_weight = sum(weights)
        score = sum(similarity * weight for similarity, weight in zip(similarities, weights)) / total_weight
        best_index = max(range(len(similarities)), key=similarities.__getitem__)
        return {
            "forest_match_score": round(score, 4),
            "coverage": round(sum(value >= self.threshold for value in similarities) / len(similarities), 4),
            "best_similarity": round(similarities[best_index], 4),
            "best_match_run_idx": references[best_index].run_idx,
            "n_reference_trees": len(references),
        }
