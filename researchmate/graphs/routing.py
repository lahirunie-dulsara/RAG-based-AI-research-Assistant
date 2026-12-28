"""Conditional routing for the controlled research workflow graph."""

from researchmate.graphs.state import ResearchState


def route_by_task_type(state: ResearchState) -> str:
    """Choose a dedicated workflow branch from the normalized task type."""
    task_type = state.get("task_type")
    if task_type in {"summary", "comparison", "disagreement"}:
        return task_type
    return "qa"
