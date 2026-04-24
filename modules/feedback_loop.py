"""
TEAR — Stage 6 Fix: Optional Feedback Loop
--------------------------------------------
The methodology diagram Stage 6 shows:
  "Generate final answer → Evaluate with EM, F1 Score"
  + "Optional feedback loop"

If the generated answer scores below a quality threshold,
the feedback loop triggers one additional retrieval pass
with an enriched query — then re-generates.
"""

import re
from dataclasses import dataclass
from typing import Optional
from loguru import logger


@dataclass
class FeedbackResult:
    triggered: bool
    original_answer: str
    improved_answer: str
    original_f1: float
    improved_f1: Optional[float]
    enriched_query: Optional[str]


class FeedbackLoop:
    """
    Stage 6: Generation + Evaluation + Feedback.

    Workflow:
    1. Generate answer
    2. Self-assess quality (token overlap heuristic)
    3. If quality < threshold: enrich query → re-retrieve → re-generate
    4. Return the better answer
    """

    def __init__(self, config):
        self.enabled = config.enable_feedback_loop
        self.min_f1 = config.feedback_min_f1

    def evaluate_and_refine(
        self,
        query: str,
        answer: str,
        context: str,
        pipeline,
    ) -> FeedbackResult:
        if not self.enabled:
            return FeedbackResult(
                triggered=False, original_answer=answer, improved_answer=answer,
                original_f1=1.0, improved_f1=None, enriched_query=None,
            )

        original_f1 = self._self_assess(query, answer)
        logger.info(f"[Feedback] Self-F1={original_f1:.3f} threshold={self.min_f1}")

        if original_f1 >= self.min_f1:
            logger.info("[Feedback] Quality OK — no retry")
            return FeedbackResult(
                triggered=False, original_answer=answer, improved_answer=answer,
                original_f1=original_f1, improved_f1=None, enriched_query=None,
            )

        # Quality too low: enrich and retry once
        enriched_query = self._enrich_query(query, answer)
        logger.info(f"[Feedback] Retry with enriched query: {enriched_query}")

        try:
            docs = pipeline.retrieval_engine.retrieve(enriched_query, k=pipeline.config.k_complex)
            reranked = pipeline.reranker.rerank(enriched_query, docs)
            scored = pipeline.utility_scorer.score(reranked)
            selected, _ = pipeline.budget_selector.select(scored)
            filtered = pipeline.redundancy_filter.filter(selected)
            compressed, _ = pipeline.compressor.compress(enriched_query, filtered)
            new_context = pipeline.compressor.build_context(compressed)
            gen = pipeline.generator.generate(query=query, context=new_context)
            improved = gen.answer
            improved_f1 = self._self_assess(query, improved)
            final = improved if improved_f1 >= original_f1 else answer
            logger.info(f"[Feedback] Retry F1={improved_f1:.3f} → using {'improved' if improved_f1 >= original_f1 else 'original'}")
            return FeedbackResult(
                triggered=True, original_answer=answer, improved_answer=final,
                original_f1=original_f1, improved_f1=improved_f1, enriched_query=enriched_query,
            )
        except Exception as e:
            logger.warning(f"[Feedback] Retry error: {e}")
            return FeedbackResult(
                triggered=False, original_answer=answer, improved_answer=answer,
                original_f1=original_f1, improved_f1=None, enriched_query=enriched_query,
            )

    def _self_assess(self, query: str, answer: str) -> float:
        if not answer or len(answer.split()) < 3:
            return 0.0
        bad = ["i cannot find", "not in the context", "i don't know", "llm not loaded"]
        if any(p in answer.lower() for p in bad):
            return 0.05
        q = set(self._normalize(query).split())
        a = set(self._normalize(answer).split())
        if not q or not a:
            return 0.0
        common = q & a
        p = len(common) / len(a)
        r = len(common) / len(q)
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return min(f1 + min(len(answer.split()) / 30, 0.3), 1.0)

    def _enrich_query(self, query: str, answer: str) -> str:
        stop = {"the","a","an","is","in","of","and","to","that","i","cannot","not","context"}
        words = [w for w in self._normalize(answer).split() if w not in stop and len(w) > 3][:4]
        return f"{query} {' '.join(words)}" if words else query

    def _normalize(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r'\b(a|an|the)\b', ' ', text)
        return re.sub(r'[^a-z0-9\s]', '', text).strip()
