"""
TEAR — Core Pipeline Orchestrator (Fixed)
==========================================
Methodology diagram compliance fixes applied:
  [FIX 1] LLM: meta-llama/Meta-Llama-3-8B-Instruct (was 70B)
  [FIX 2] Stage 2: Simple queries routed DIRECT to LLM (bypass retrieval)
  [FIX 3] Stage 6: Optional feedback loop after generation
  [FIX 4] Stage 4 order: filter redundancy BEFORE budget selection

Correct pipeline per diagram:
  Query
  → [1] Complexity Estimation
  → [2] Query Routing (simple → direct LLM | else → full pipeline)
  → [3] Adaptive Hybrid Retrieval (FAISS + BM25, dynamic k)
  → [4] Re-ranking + Utility Scoring + Redundancy Filter + Budget Selection
  → [5] Diversity Filtering + Context Compression
  → [6] LLM Generation + Evaluation + Optional Feedback Loop
"""

import time
from typing import Optional
from dataclasses import dataclass, field

from loguru import logger
from sentence_transformers import SentenceTransformer

from config import TEARConfig, config as default_config
from modules.complexity_estimator import QueryComplexityEstimator, ComplexityResult
from modules.retrieval_engine import AdaptiveRetrievalEngine, RetrievedDocument
from modules.pipeline_modules import (
    Reranker, TokenUtilityScorer,
    BudgetConstrainedSelector, RedundancyFilter, ContextCompressor
)
from modules.llm_generator import LLMGenerator, GenerationResult
from modules.query_router import SimpleQueryRouter, RoutingDecision
from modules.feedback_loop import FeedbackLoop, FeedbackResult


@dataclass
class TEARResult:
    """Complete pipeline output."""
    query: str
    answer: str

    # Routing
    route: str                      # "direct_llm" | "full_pipeline"
    feedback_triggered: bool = False

    # Pipeline stats
    complexity_score: float = 0.0
    complexity_label: str = ""
    k_used: int = 0

    docs_retrieved: int = 0
    docs_after_filter: int = 0
    docs_in_context: int = 0

    tokens_retrieved: int = 0
    tokens_in_context: int = 0
    tokens_saved: int = 0
    token_budget: int = 0

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0

    passages: list = field(default_factory=list)
    complexity_features: dict = field(default_factory=dict)


class TEARPipeline:
    """
    Full TEAR Pipeline (methodology-compliant).

    Stage 1: Complexity Estimation
    Stage 2: Query Analysis & Routing  ← NEW: simple → direct LLM
    Stage 3: Adaptive Hybrid Retrieval (FAISS + BM25, dynamic k)
    Stage 4: Re-rank → Utility Score → Redundancy Filter → Budget Select  ← ORDER FIXED
    Stage 5: Context Compression
    Stage 6: LLM Generation + Feedback Loop  ← NEW: optional feedback
    """

    def __init__(self, cfg: TEARConfig = None):
        self.config = cfg or default_config
        logger.info("Initializing TEAR Pipeline (methodology-compliant)...")

        # Load shared embedding model (ONE INSTANCE)
        logger.info("Loading shared embedding model (ONE INSTANCE)...")
        self.shared_encoder = SentenceTransformer(self.config.embed_model_id)
        logger.info("Shared encoder ready.")

        # Stage 1
        self.complexity_estimator = QueryComplexityEstimator(self.config, self.shared_encoder)

        # Stage 2
        self.router = SimpleQueryRouter(self.config)

        # Stage 3
        self.retrieval_engine = AdaptiveRetrievalEngine(self.config, self.shared_encoder)

        # Stage 4
        self.reranker = Reranker(self.config, self.shared_encoder, use_cross_encoder=False)
        self.utility_scorer = TokenUtilityScorer()
        self.redundancy_filter = RedundancyFilter(self.config, self.shared_encoder)        # ORDER FIXED: before budget
        self.budget_selector = BudgetConstrainedSelector(self.config.token_budget)

        # Stage 5
        self.compressor = ContextCompressor(self.config, self.shared_encoder)

        # Stage 6
        self.generator = LLMGenerator(self.config)
        self.feedback_loop = FeedbackLoop(self.config)

        logger.info("TEAR Pipeline ready.")

    def run(self, query: str) -> TEARResult:
        """Execute the full TEAR pipeline on a query."""
        t_start = time.time()

        # ── Stage 1: Complexity Estimation ────────────────────
        complexity: ComplexityResult = self.complexity_estimator.estimate(query)
        logger.info(
            f"[Stage 1] Complexity={complexity.complexity_label} "
            f"(score={complexity.complexity_score:.3f})"
        )

        # ── Stage 2: Query Routing ─────────────────────────────
        # FIX 2: Simple queries bypass retrieval entirely
        routing: RoutingDecision = self.router.route(
            complexity.complexity_label,
            complexity.complexity_score,
            query
        )

        if routing.route == "direct_llm":
            return self._direct_llm_route(query, complexity, t_start)

        # ── Stage 3: Adaptive Hybrid Retrieval ────────────────
        k = complexity.suggested_k
        retrieved = self.retrieval_engine.retrieve(query=query, k=k)
        tokens_retrieved = sum(d.token_count for d in retrieved)
        logger.info(f"[Stage 3] Retrieved {len(retrieved)} docs ({tokens_retrieved} tokens), k={k}")

        # ── Stage 4: Re-rank → Utility → Filter → Budget ──────
        # FIX 4: redundancy filter NOW runs BEFORE budget selection
        reranked = self.reranker.rerank(query, retrieved, top_n=self.config.rerank_top_n)
        logger.info(f"[Stage 4a] Reranked: {len(reranked)} docs")

        scored = self.utility_scorer.score(reranked)
        logger.info("[Stage 4b] Utility scores applied")

        # Redundancy filter BEFORE budget — removes dupes first
        filtered = self.redundancy_filter.filter(scored)
        logger.info(f"[Stage 4c] After redundancy filter: {len(filtered)} docs")

        # Budget selection on already-filtered set
        selected, tokens_selected = self.budget_selector.select(filtered)
        logger.info(
            f"[Stage 4d] Budget selection: {len(selected)} docs, "
            f"{tokens_selected}/{self.config.token_budget} tokens"
        )

        # ── Stage 5: Context Compression ──────────────────────
        compressed, tokens_saved = self.compressor.compress(query, selected)
        context = self.compressor.build_context(compressed)
        tokens_in_context = sum(d.token_count for d in compressed)
        logger.info(f"[Stage 5] Compressed: {tokens_in_context} tokens (saved {tokens_saved})")

        # ── Stage 6: Generation + Feedback Loop ───────────────
        answer = "[LLM not loaded]"
        prompt_tokens = completion_tokens = total_tokens = 0
        feedback_triggered = False

        if self.generator:
            # ✅ Step 5: Adaptive answer length based on complexity
            max_ans_tokens = 50 if complexity.complexity_label == "simple" else \
                              120 if complexity.complexity_label == "moderate" else 250
            
            gen: GenerationResult = self.generator.generate(
                query=query, context=context, max_new_tokens=max_ans_tokens
            )
            answer = gen.answer
            prompt_tokens = gen.prompt_tokens
            completion_tokens = gen.completion_tokens
            total_tokens = gen.total_tokens

            # FIX 3: Optional feedback loop (Stage 6 of diagram)
            if self.feedback_loop:
                fb: FeedbackResult = self.feedback_loop.evaluate_and_refine(
                    query=query,
                    answer=answer,
                    context=context,
                    pipeline=self,
                )
                answer = fb.improved_answer
                feedback_triggered = fb.triggered

        latency = round(time.time() - t_start, 3)
        logger.info(f"[Stage 6] Complete in {latency}s | feedback={feedback_triggered}")

        passages = [
            {
                "doc_id": d.doc_id,
                "text": d.text[:300] + "..." if len(d.text) > 300 else d.text,
                "score": round(d.score, 4),
                "source": d.source,
                "token_count": d.token_count,
            }
            for d in compressed
        ]

        return TEARResult(
            query=query,
            answer=answer,
            route="full_pipeline",
            feedback_triggered=feedback_triggered,
            complexity_score=complexity.complexity_score,
            complexity_label=complexity.complexity_label,
            k_used=k,
            docs_retrieved=len(retrieved),
            docs_after_filter=len(filtered),
            docs_in_context=len(compressed),
            tokens_retrieved=tokens_retrieved,
            tokens_in_context=tokens_in_context,
            tokens_saved=tokens_saved,
            token_budget=self.config.token_budget,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=latency,
            passages=passages,
            complexity_features=complexity.features,
        )

    def _direct_llm_route(
        self,
        query: str,
        complexity: ComplexityResult,
        t_start: float,
    ) -> TEARResult:
        """
        Stage 2 bypass: simple query goes directly to LLM with no retrieval.
        This is the key efficiency optimization for simple factual queries.
        """
        logger.info("[Stage 2] Direct LLM route — no retrieval")
        answer = "[LLM not loaded]"
        prompt_tokens = completion_tokens = total_tokens = 0

        if self.generator:
            gen: GenerationResult = self.generator.generate(
                query=query,
                context="Answer from your own knowledge. No external context provided.",
                is_direct=True,
            )
            answer = gen.answer
            prompt_tokens = gen.prompt_tokens
            completion_tokens = gen.completion_tokens
            total_tokens = gen.total_tokens

        latency = round(time.time() - t_start, 3)
        return TEARResult(
            query=query,
            answer=answer,
            route="direct_llm",
            feedback_triggered=False,
            complexity_score=complexity.complexity_score,
            complexity_label=complexity.complexity_label,
            k_used=0,
            docs_retrieved=0,
            docs_after_filter=0,
            docs_in_context=0,
            tokens_retrieved=0,
            tokens_in_context=0,
            tokens_saved=0,
            token_budget=self.config.token_budget,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_seconds=latency,
            passages=[],
            complexity_features=complexity.features,
        )

    def run_stream(self, query: str):
        """Streaming variant — yields tokens AND then yields final metadata."""
        t_start = time.time()
        if not self.generator:
            raise RuntimeError("LLM not loaded")

        complexity = self.complexity_estimator.estimate(query)
        routing = self.router.route(complexity.complexity_label, complexity.complexity_score)

        passages = []
        tokens_retrieved = 0
        tokens_in_context = 0
        tokens_saved = 0
        
        if routing.route == "direct_llm":
            context = "Answer from your own knowledge. No external context provided."
        else:
            k = complexity.suggested_k
            retrieved = self.retrieval_engine.retrieve(query=query, k=k)
            tokens_retrieved = sum(d.token_count for d in retrieved)
            reranked = self.reranker.rerank(query, retrieved)
            scored = self.utility_scorer.score(reranked)
            filtered = self.redundancy_filter.filter(scored)
            selected, _ = self.budget_selector.select(filtered)
            compressed, _ = self.compressor.compress(query, selected)
            tokens_in_context = sum(d.token_count for d in compressed)
            tokens_saved = sorted([0, tokens_retrieved - tokens_in_context]) # simple diff
            context = self.compressor.build_context(compressed)
            passages = [
                {
                    "doc_id": d.doc_id,
                    "text": d.text[:300] + "..." if len(d.text) > 300 else d.text,
                    "score": round(d.score, 4),
                    "source": d.source,
                    "token_count": d.token_count,
                }
                for d in compressed
            ]

        # Generator for tokens
        is_direct = (routing.route == "direct_llm")
        max_ans_tokens = 15 if complexity.complexity_label == "simple" else \
                          25 if complexity.complexity_label == "moderate" else 40
                          
        full_answer = ""
        for token in self.generator.generate_stream(query=query, context=context, max_new_tokens=max_ans_tokens, is_direct=is_direct):
            full_answer += token
            yield {"token": token}

        latency = round(time.time() - t_start, 3)
        
        # Finally, yield the metadata
        yield {
            "metadata": {
                "query": query,
                "answer": full_answer,
                "route": routing.route,
                "complexity_score": complexity.complexity_score,
                "complexity_label": complexity.complexity_label,
                "k_used": complexity.suggested_k if routing.route != "direct_llm" else 0,
                "docs_in_context": len(passages),
                "tokens_retrieved": tokens_retrieved,
                "tokens_in_context": tokens_in_context,
                "tokens_saved": tokens_retrieved - tokens_in_context if routing.route != "direct_llm" else 0,
                "token_budget": self.config.token_budget,
                "latency_seconds": latency,
                "passages": passages,
                "complexity_features": complexity.features,
            }
        }
