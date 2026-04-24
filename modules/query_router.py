"""
TEAR — Stage 2 Fix: Simple Query Router
----------------------------------------
The methodology diagram explicitly requires:
  "Route Simple queries to direct LLM"

If a query is classified as 'simple', it bypasses the full retrieval
pipeline and goes directly to the LLM — saving latency and tokens.

This is the key efficiency gain for factual, single-hop questions like:
  "Who wrote Hamlet?" → direct LLM, no retrieval needed
  "What is the capital of France?" → direct LLM

Only moderate and complex queries go through the full TEAR pipeline.
"""

from dataclasses import dataclass
from loguru import logger


@dataclass
class RoutingDecision:
    route: str           # "direct_llm" | "full_pipeline"
    reason: str
    complexity_label: str
    complexity_score: float


class SimpleQueryRouter:
    """
    Stage 2: Query Analysis & Routing.
    
    Routes:
      simple   → direct LLM (no retrieval)
      moderate → full TEAR pipeline
      complex  → full TEAR pipeline
    """

    def __init__(self, config):
        self.enabled = config.route_simple_to_llm

    def route(self, complexity_label: str, complexity_score: float, query: str) -> RoutingDecision:
        q = query.lower().strip()

        # 🚨 RULE 1: Definitions MUST use retrieval
        if q.startswith(("what is", "define", "explain", "describe")):
            logger.info("[Router] Definition query → FULL pipeline (forced retrieval)")
            return RoutingDecision(
                route="full_pipeline",
                reason="Definition query requires retrieval",
                complexity_label=complexity_label,
                complexity_score=complexity_score,
            )

        # 🚨 RULE 2: Only factual short queries go direct
        if self.enabled and complexity_label == "simple":
            if q.startswith(("who is", "when was", "where is", "who wrote", "when did")):
                logger.info("[Router] Simple factual query → DIRECT LLM")
                return RoutingDecision(
                    route="direct_llm",
                    reason="Simple factual query — retrieval bypassed",
                    complexity_label=complexity_label,
                    complexity_score=complexity_score,
                )

        # 🚨 RULE 3: Everything else uses retrieval
        logger.info("[Router] Using FULL pipeline")
        return RoutingDecision(
            route="full_pipeline",
            reason="Requires retrieval",
            complexity_label=complexity_label,
            complexity_score=complexity_score,
        )