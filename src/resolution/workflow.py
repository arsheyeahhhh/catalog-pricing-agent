"""Stateful LangGraph orchestration connecting SKU resolution, pricing, and review routing."""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.extraction.schemas import NormalizedProduct
from src.pricing.calculator import PricingResult, calculate_pricing
from src.resolution.matcher import (
    DEFAULT_REVIEW_QUEUE_DIR,
    HybridSKUMatcher,
    ResolutionResult,
    resolve_sku,
    route_to_review_queue,
)

WorkflowStatus = Literal["APPROVED", "ANOMALY_FLAGGED", "REVIEW_QUEUED", "ANALYTICS_ONLY"]


class AgentWorkflowState(TypedDict):
    """Shared state passed across LangGraph nodes."""

    product: NormalizedProduct
    resolution: ResolutionResult | None
    pricing: PricingResult | None
    final_status: WorkflowStatus | None
    review_queue_path: str | None
    audit_trail: Annotated[list[str], operator.add]


def _route_after_resolution(
    state: AgentWorkflowState,
) -> Literal["calculate_pricing", "route_to_review_queue"]:
    resolution = state.get("resolution")
    if resolution is not None and resolution.decision == "MATCH" and resolution.best_match is not None:
        return "calculate_pricing"
    return "route_to_review_queue"


def _route_after_pricing(
    state: AgentWorkflowState,
) -> Literal["flag_anomalies", "approve"]:
    pricing = state.get("pricing")
    if pricing is None or pricing.has_anomaly:
        return "flag_anomalies"
    return "approve"


def build_catalog_pricing_graph(
    *,
    matcher: HybridSKUMatcher | None = None,
    resolver: Callable[[NormalizedProduct], ResolutionResult] | None = None,
    review_queue_dir: Path | str = DEFAULT_REVIEW_QUEUE_DIR,
    batch_id: str | None = None,
) -> Any:
    """Build and compile the catalog-pricing LangGraph workflow."""
    resolve_fn = resolver or (lambda product: resolve_sku(product, matcher=matcher))

    def resolve_sku_node(state: AgentWorkflowState) -> dict[str, Any]:
        resolution = resolve_fn(state["product"])
        return {
            "resolution": resolution,
            "audit_trail": [f"resolve_sku:{resolution.decision}:{resolution.confidence:.4f}"],
        }

    def calculate_pricing_node(state: AgentWorkflowState) -> dict[str, Any]:
        resolution = state.get("resolution")
        if resolution is None or resolution.best_match is None:
            raise ValueError("Cannot calculate pricing without a matched catalog SKU.")
        pricing = calculate_pricing(state["product"], resolution.best_match)
        return {
            "pricing": pricing,
            "audit_trail": [
                f"calculate_pricing:{pricing.sku_id}:anomalies={len(pricing.anomaly_flags)}"
            ],
        }

    def flag_anomalies_node(state: AgentWorkflowState) -> dict[str, Any]:
        pricing = state.get("pricing")
        flags = ",".join(pricing.anomaly_flags) if pricing is not None else "missing_pricing"
        return {
            "final_status": "ANOMALY_FLAGGED",
            "audit_trail": [f"flag_anomalies:{flags}"],
        }

    def approve_node(_state: AgentWorkflowState) -> dict[str, Any]:
        return {
            "final_status": "APPROVED",
            "audit_trail": ["approve"],
        }

    def route_to_review_queue_node(state: AgentWorkflowState) -> dict[str, Any]:
        resolution = state.get("resolution")
        if resolution is None:
            raise ValueError("Cannot route to review queue without a resolution result.")
        queued_path = route_to_review_queue(
            resolution,
            state["product"],
            queue_dir=review_queue_dir,
            batch_id=batch_id,
        )
        return {
            "final_status": "REVIEW_QUEUED",
            "review_queue_path": str(queued_path) if queued_path is not None else None,
            "audit_trail": [f"route_to_review_queue:{resolution.decision}"],
        }

    graph = StateGraph(AgentWorkflowState)
    graph.add_node("resolve_sku", resolve_sku_node)
    graph.add_node("calculate_pricing", calculate_pricing_node)
    graph.add_node("flag_anomalies", flag_anomalies_node)
    graph.add_node("approve", approve_node)
    graph.add_node("route_to_review_queue", route_to_review_queue_node)

    graph.add_edge(START, "resolve_sku")
    graph.add_conditional_edges(
        "resolve_sku",
        _route_after_resolution,
        {
            "calculate_pricing": "calculate_pricing",
            "route_to_review_queue": "route_to_review_queue",
        },
    )
    graph.add_conditional_edges(
        "calculate_pricing",
        _route_after_pricing,
        {
            "flag_anomalies": "flag_anomalies",
            "approve": "approve",
        },
    )
    graph.add_edge("flag_anomalies", END)
    graph.add_edge("approve", END)
    graph.add_edge("route_to_review_queue", END)

    return graph.compile()


def run_pricing_workflow(
    product: NormalizedProduct,
    *,
    matcher: HybridSKUMatcher | None = None,
    resolver: Callable[[NormalizedProduct], ResolutionResult] | None = None,
    review_queue_dir: Path | str = DEFAULT_REVIEW_QUEUE_DIR,
    batch_id: str | None = None,
) -> AgentWorkflowState:
    """Run a single NormalizedProduct through the compiled LangGraph workflow."""
    compiled = build_catalog_pricing_graph(
        matcher=matcher,
        resolver=resolver,
        review_queue_dir=review_queue_dir,
        batch_id=batch_id,
    )
    initial_state: AgentWorkflowState = {
        "product": product,
        "resolution": None,
        "pricing": None,
        "final_status": None,
        "review_queue_path": None,
        "audit_trail": [],
    }
    return compiled.invoke(initial_state)


__all__ = [
    "AgentWorkflowState",
    "WorkflowStatus",
    "build_catalog_pricing_graph",
    "run_pricing_workflow",
]
