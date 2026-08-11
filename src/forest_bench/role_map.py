from __future__ import annotations

DEFAULT_ROLES = {
    "solver": "reasoner",
    "assistant": "reasoner",
    "agent": "reasoner",
    "coordinator": "coordinator",
    "merger": "coordinator",
    "synthesizer": "coordinator",
    "reviewer": "reviewer",
    "critic": "reviewer",
    "planner": "coordinator",
    "user": "user",
    "human": "user",
}


def resolve_role(agent_id: str, role: str | None = None) -> str:
    role_value = (role or "").lower().strip()
    if role_value and role_value != "unknown":
        return DEFAULT_ROLES.get(role_value, role_value)
    agent_value = agent_id.lower().strip()
    if agent_value in DEFAULT_ROLES:
        return DEFAULT_ROLES[agent_value]
    if agent_value.startswith("debater"):
        return "debater"
    if agent_value.startswith("peer"):
        return "peer"
    if agent_value.startswith("worker") or agent_value.startswith("expert"):
        return "worker"
    if agent_value.startswith("agent_") or agent_value.startswith("assistantagent_"):
        return "reasoner"
    return agent_value
