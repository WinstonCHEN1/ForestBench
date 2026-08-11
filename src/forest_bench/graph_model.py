from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


@dataclass
class AgentNode:
    agent_id: str
    role: str = "unknown"
    msg_count: int = 0
    token_count: int = 0

    @classmethod
    def from_dict(cls, data: dict) -> "AgentNode":
        return cls(
            agent_id=data["agent_id"],
            role=data.get("role", "unknown"),
            msg_count=data.get("msg_count", 0),
            token_count=data.get("token_count", 0),
        )


@dataclass
class CollabEdge:
    src: str
    dst: str
    edge_type: str = "message"
    weight: float = 1.0
    content_hash: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "CollabEdge":
        return cls(
            src=data.get("src", ""),
            dst=data.get("dst", ""),
            edge_type=data.get("edge_type", "message"),
            weight=data.get("weight", 1.0),
            content_hash=data.get("content_hash", ""),
        )


@dataclass
class CollabGraph:
    graph_id: str
    task_id: str
    run_idx: int = 0
    system: str = "unknown"
    model: str = "unknown"
    correct: bool | None = None
    token_cost: int = 0
    final_answer: str = ""
    nodes: dict[str, AgentNode] = field(default_factory=dict)
    edges: list[CollabEdge] = field(default_factory=list)
    rank_score: float | None = None

    @property
    def n_agents(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def add_agent(self, agent_id: str, role: str = "unknown") -> None:
        if agent_id not in self.nodes:
            self.nodes[agent_id] = AgentNode(agent_id=agent_id, role=role)

    def add_edge(self, src: str, dst: str, edge_type: str, content: str = "") -> None:
        content_hash = hashlib.md5(content[:512].encode()).hexdigest()[:8] if content else ""
        for edge in self.edges:
            if edge.src == src and edge.dst == dst and edge.edge_type == edge_type:
                edge.weight += 1.0
                return
        self.edges.append(CollabEdge(src, dst, edge_type, 1.0, content_hash))

    @classmethod
    def from_dict(cls, data: dict) -> "CollabGraph":
        graph = cls(
            graph_id=data["graph_id"],
            task_id=data["task_id"],
            run_idx=data.get("run_idx", 0),
            system=data.get("system", "unknown"),
            model=data.get("model", "unknown"),
            correct=data.get("correct"),
            token_cost=data.get("token_cost", 0),
            final_answer=data.get("final_answer", ""),
            rank_score=data.get("rank_score"),
        )
        graph.nodes = {node["agent_id"]: AgentNode.from_dict(node) for node in data.get("nodes", [])}
        graph.edges = [CollabEdge.from_dict(edge) for edge in data.get("edges", [])]
        return graph

    @classmethod
    def load(cls, path: str) -> "CollabGraph":
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


class TraceToGraph:
    def convert(self, record: dict, run_idx: int = 0) -> CollabGraph:
        task_id = record["task_id"]
        graph = CollabGraph(
            graph_id=f"{task_id}_run{run_idx}",
            task_id=task_id,
            run_idx=run_idx,
            system=record.get("system", "unknown"),
            model=record.get("model", "unknown"),
            correct=record.get("correct"),
            token_cost=record.get("token_cost", 0),
            final_answer=str(record.get("final_answer") or ""),
        )
        for event in record.get("trace", []):
            event_type = event.get("type")
            agent = event.get("agent", "unknown")
            graph.add_agent(agent, event.get("role", "unknown"))
            if event_type == "agent_message":
                receiver = event.get("to", "")
                if receiver and receiver != "ALL":
                    graph.add_agent(receiver)
                    graph.add_edge(agent, receiver, "message", str(event.get("content", "")))
            elif event_type == "tool_call":
                tool = f'__tool__{event.get("tool", "tool")}'
                graph.add_agent(tool, "tool")
                graph.add_edge(agent, tool, "tool_call")
                graph.add_edge(tool, agent, "tool_result", str(event.get("result", "")))
        return graph
