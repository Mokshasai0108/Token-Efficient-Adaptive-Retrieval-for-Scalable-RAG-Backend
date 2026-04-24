# TEAR Modules Package (methodology-compliant)
from modules.complexity_estimator import QueryComplexityEstimator, ComplexityResult
from modules.query_router import SimpleQueryRouter, RoutingDecision
from modules.retrieval_engine import AdaptiveRetrievalEngine, RetrievedDocument
from modules.pipeline_modules import (
    Reranker, TokenUtilityScorer,
    BudgetConstrainedSelector, RedundancyFilter, ContextCompressor,
)
from modules.llm_generator import LLMGenerator, GenerationResult
from modules.feedback_loop import FeedbackLoop, FeedbackResult
from modules.dataset_loader import DatasetLoader, TEARDocument
from modules.evaluator import TEAREvaluator, EvalMetrics
