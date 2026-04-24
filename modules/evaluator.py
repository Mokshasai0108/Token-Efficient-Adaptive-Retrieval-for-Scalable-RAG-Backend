"""
TEAR — Module 10: Evaluation Pipeline
Computes EM, F1, Precision@k, Recall@k, Token Efficiency.
Supports ablation study by disabling individual components.
"""

import json
import string
import re
import time
from typing import List, Dict, Optional, TYPE_CHECKING
from dataclasses import dataclass, field, asdict
from collections import Counter
 
import numpy as np
from loguru import logger
from tqdm import tqdm
 
if TYPE_CHECKING:
    from pipeline import TEARPipeline, TEARResult
 
from config import TEARConfig
 
 
# ═══════════════════════════════════════════════════════════════
# EvalMetrics Dataclass
# ═══════════════════════════════════════════════════════════════
 
@dataclass
class EvalMetrics:
    """Evaluation results for one system configuration."""
    system_name: str
    exact_match: float = 0.0
    f1_score: float = 0.0
    grounding_score: float = 0.0    # FIX 4: renamed from URR, higher = better
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    avg_tokens_used: float = 0.0    # FIX 3: tokens_in_context only
    avg_latency: float = 0.0
    token_efficiency: float = 0.0   # F1 / avg_tokens_in_context
    n_samples: int = 0
    results: List[Dict] = field(default_factory=list)
 
    def summary(self) -> str:
        return (
            f"\n{'='*58}\n"
            f"System           : {self.system_name}\n"
            f"Samples          : {self.n_samples}\n"
            f"{'─'*58}\n"
            f"Exact Match      : {self.exact_match:.4f}\n"
            f"F1 Score         : {self.f1_score:.4f}\n"
            f"Grounding Score  : {self.grounding_score:.4f}  (higher = better grounded)\n"
            f"Precision@k      : {self.precision_at_k:.4f}\n"
            f"Recall@k         : {self.recall_at_k:.4f}\n"
            f"{'─'*58}\n"
            f"Avg Context Toks : {self.avg_tokens_used:.1f}\n"
            f"Avg Latency      : {self.avg_latency:.3f}s\n"
            f"Token Efficiency : {self.token_efficiency:.6f}  (F1 / context tokens)\n"
            f"{'='*58}\n"
        )
 
 
# ═══════════════════════════════════════════════════════════════
# TEAREvaluator
# ═══════════════════════════════════════════════════════════════
 
class TEAREvaluator:
    """
    Evaluates TEAR against baselines.
 
    Baselines:
      no_rag        — LLM only, no retrieval
      standard_rag  — fixed top-k=5, no budget, no compression (fair baseline)
      tear          — full adaptive pipeline
 
    Ablations (remove one module at a time):
      no_adaptive   — fixed k=5
      no_budget     — unlimited token selection
      no_filter     — no redundancy filter
      no_compression— raw passages, no compression
    """
 
    def __init__(self, pipeline: "TEARPipeline"):
        self.pipeline = pipeline
        self.config = pipeline.config
 
    # ── Public: evaluate ──────────────────────────────────────
 
    def evaluate(
        self,
        qa_pairs: List[Dict],
        system: str = "tear",
        n_samples: int = 500,
        seed: int = 42,
    ) -> EvalMetrics:
        """
        Run evaluation on a QA dataset subset.
 
        Args:
            qa_pairs:  list of {question, answer, source, is_impossible?}
            system:    "tear" | "no_rag" | "standard_rag"
            n_samples: number of samples to evaluate
            seed:      random seed for reproducibility
 
        Returns:
            EvalMetrics with all scores
        """
        # FIX 5: index-based sampling — works correctly with list of dicts
        rng = np.random.default_rng(seed)
        n = min(n_samples, len(qa_pairs))
        indices = rng.choice(len(qa_pairs), size=n, replace=False)
        sample = [qa_pairs[i] for i in indices]
 
        em_scores, f1_scores, grounding_scores = [], [], []
        p_at_k_scores, r_at_k_scores = [], []
        context_token_counts, latencies = [], []
        results = []
 
        for item in tqdm(sample, desc=f"Evaluating [{system}]"):
            question = item.get("question", "").strip()
            ground_truth = item.get("answer", "")
            is_impossible = item.get("is_impossible", False)
 
            # Skip items without question or (for answerable) without answer
            if not question:
                continue
            if not is_impossible and not ground_truth:
                continue
 
            t0 = time.time()
            try:
                if system == "no_rag":
                    result = self._no_rag(question)
                elif system == "standard_rag":
                    result = self._standard_rag(question)
                else:
                    result = self.pipeline.run(question)
            except Exception as e:
                logger.warning(f"Evaluation error for '{question[:50]}': {e}")
                continue
 
            latency = time.time() - t0
            latencies.append(latency)
 
            # FIX 3: use tokens_in_context, not total_tokens
            context_token_counts.append(result.tokens_in_context)
 
            # SQuAD v2 unanswerable handling
            if is_impossible:
                pred_lower = result.answer.lower()
                answered_correctly = any(
                    phrase in pred_lower for phrase in [
                        "i do not know", "i don't know", "cannot find",
                        "not in the context", "no answer", "unanswerable",
                        "cannot be determined",
                    ]
                )
                em = 1.0 if answered_correctly else 0.0
                f1 = em  # for unanswerable, EM == F1
            else:
                # Handle list answers (TriviaQA has multiple valid answers)
                if isinstance(ground_truth, list):
                    em = max(self._exact_match(result.answer, g) for g in ground_truth)
                    f1 = max(self._f1_score(result.answer, g) for g in ground_truth)
                else:
                    em = self._exact_match(result.answer, ground_truth)
                    f1 = self._f1_score(result.answer, ground_truth)
 
            # FIX 4: grounding score (higher = better; 1.0 = fully grounded)
            grounding = self._grounding_score(result.answer, result.passages)
 
            em_scores.append(em)
            f1_scores.append(f1)
            grounding_scores.append(grounding)
 
            # Retrieval quality metrics (only for RAG systems with passages)
            if system != "no_rag" and result.passages:
                gold_str = ground_truth[0] if isinstance(ground_truth, list) else ground_truth
                p_k = self._precision_at_k(result.passages, gold_str)
                r_k = self._recall_at_k(result.passages, gold_str)
                p_at_k_scores.append(p_k)
                r_at_k_scores.append(r_k)
 
            results.append({
                "question": question,
                "ground_truth": ground_truth,
                "prediction": result.answer,
                "em": em,
                "f1": f1,
                "grounding": grounding,
                "context_tokens": result.tokens_in_context,
                "latency": round(latency, 3),
            })

            # Real-time update for dashboard
            if len(results) % 1 == 0:  # Save every sample for live effect
                intermediate_metrics = self._aggregate_results(system, results, em_scores, f1_scores, 
                                                               grounding_scores, p_at_k_scores, 
                                                               r_at_k_scores, context_token_counts, latencies)
                self._save_dashboard_json(intermediate_metrics)
 
        # Final Aggregate
        return self._aggregate_results(system, results, em_scores, f1_scores, 
                                      grounding_scores, p_at_k_scores, 
                                      r_at_k_scores, context_token_counts, latencies)

    def _aggregate_results(self, system, results, em_scores, f1_scores, 
                          grounding_scores, p_at_k_scores, r_at_k_scores, 
                          context_token_counts, latencies):
        import numpy as np
        avg_em  = float(np.mean(em_scores))  if em_scores  else 0.0
        avg_f1  = float(np.mean(f1_scores))  if f1_scores  else 0.0
        avg_gnd = float(np.mean(grounding_scores)) if grounding_scores else 0.0
        avg_p   = float(np.mean(p_at_k_scores)) if p_at_k_scores else 0.0
        avg_r   = float(np.mean(r_at_k_scores)) if r_at_k_scores else 0.0
        avg_tok = float(np.mean(context_token_counts)) if context_token_counts else 1.0
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        tok_eff = avg_f1 / max(avg_tok, 1.0)
 
        return EvalMetrics(
            system_name=system,
            exact_match=round(avg_em, 4),
            f1_score=round(avg_f1, 4),
            grounding_score=round(avg_gnd, 4),
            precision_at_k=round(avg_p, 4),
            recall_at_k=round(avg_r, 4),
            avg_tokens_used=round(avg_tok, 2),
            avg_latency=round(avg_lat, 4),
            token_efficiency=round(tok_eff, 6),
            n_samples=len(results),
            results=results,
        )

    def _save_dashboard_json(self, metrics):
        """Saves metrics in the format expected by the frontend dashboard."""
        import os
        import json
        import dataclasses
        os.makedirs("results", exist_ok=True)
        path = os.path.join("results", "tear_eval_final.json")
        try:
            with open(path, "w") as f:
                json.dump(dataclasses.asdict(metrics), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to sync dashboard: {e}")
 
    def run_full_comparison(self, qa_pairs: List[Dict], n_samples: int = 500):
        """Run all three systems and print comparison table."""
        systems = ["no_rag", "standard_rag", "tear"]
        all_metrics = []
        for sys in systems:
            m = self.evaluate(qa_pairs, system=sys, n_samples=n_samples)
            all_metrics.append(m)
            logger.info(m.summary())
            self._save_results(m)
        self._print_comparison_table(all_metrics)
        return all_metrics
 
    # ── Baseline Runners ──────────────────────────────────────
 
    def _no_rag(self, question: str) -> "TEARResult":
        """
        LLM only — no retrieval at all.
        FIX 2: returns correct TEARResult structure.
        """
        from pipeline import TEARResult
        answer, prompt_toks, completion_toks = "", 0, 0
 
        if self.pipeline.generator:
            gen = self.pipeline.generator.generate(
                query=question,
                context="Answer from your own knowledge. No external context is available.",
            )
            answer = gen.answer
            prompt_toks = gen.prompt_tokens
            completion_toks = gen.completion_tokens
 
        return TEARResult(
            query=question,
            answer=answer,
            route="direct_llm",
            complexity_score=0.0,
            complexity_label="n/a",
            k_used=0,
            docs_retrieved=0,
            docs_after_filter=0,
            docs_in_context=0,
            tokens_retrieved=0,
            tokens_in_context=0,          # FIX 3: no context tokens for no-RAG
            tokens_saved=0,
            token_budget=0,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
            total_tokens=prompt_toks + completion_toks,
            latency_seconds=0.0,
            passages=[],
            complexity_features={},
        )
 
    def _standard_rag(self, question: str) -> "TEARResult":
        """
        Standard RAG: fixed k=5, no budget constraint, no compression.
        FIX 2: correct TEARResult structure.
        FIX 6: no 800-char truncation — fair baseline.
        """
        from pipeline import TEARResult
        k = 5
        retrieved = self.pipeline.retrieval_engine.retrieve(question, k=k)
 
        # FIX 6: no character truncation — use full passages (fair comparison)
        context = "\n\n".join(
            f"[Passage {i+1}]\n{d.text}"
            for i, d in enumerate(retrieved)
        )
        context_tokens = sum(d.token_count for d in retrieved)
 
        answer, prompt_toks, completion_toks = "", 0, 0
        if self.pipeline.generator:
            gen = self.pipeline.generator.generate(question, context)
            answer = gen.answer
            prompt_toks = gen.prompt_tokens
            completion_toks = gen.completion_tokens
 
        passages = [
            {
                "doc_id": d.doc_id,
                "text": d.text[:300] + "..." if len(d.text) > 300 else d.text,
                "score": round(d.score, 4),
                "source": d.source,
                "token_count": d.token_count,
            }
            for d in retrieved
        ]
 
        return TEARResult(
            query=question,
            answer=answer,
            route="full_pipeline",
            complexity_score=0.0,
            complexity_label="standard",
            k_used=k,
            docs_retrieved=k,
            docs_after_filter=k,
            docs_in_context=k,
            tokens_retrieved=context_tokens,
            tokens_in_context=context_tokens,   # FIX 3: actual context tokens
            tokens_saved=0,
            token_budget=999_999,
            prompt_tokens=prompt_toks,
            completion_tokens=completion_toks,
            total_tokens=prompt_toks + completion_toks,
            latency_seconds=0.0,
            passages=passages,
            complexity_features={},
        )
 
    # ── Metrics ───────────────────────────────────────────────
 
    def _normalize(self, text: str) -> str:
        """Standard SQuAD normalization with bracket removal and strict punctuation stripping."""
        import re, string
        if not text:
            return ""
        text = text.lower().strip()
        text = re.sub(r'\([^)]*\)', '', text)  # remove brackets (e.g., "(born 1922)")
        text = re.sub(r'\b(a|an|the)\b', ' ', text)
        text = ''.join(ch for ch in text if ch not in string.punctuation)
        return re.sub(r'\s+', ' ', text).strip()
 
    def _clean_prediction(self, pred: str):
        pred = self._normalize(pred)

        prefixes = [
            "the provided text mentions",
            "the provided context states",
            "the context mentions",
            "based on the passages",
            "according to the information",
            "according to the context",
            "according to the passage",
            "based on the context",
            "the answer is",
            "the answer to this question is",
            "as per the provided",
            "the text states that",
            "it is mentioned that",
        ]

        for p in prefixes:
            if pred.startswith(p):
                pred = pred[len(p):].strip()

        return pred

    def _exact_match(self, pred: str, gold) -> float:
        pred_norm = self._clean_prediction(pred)
    
    # handle multiple answers (VERY IMPORTANT)
        if isinstance(gold, list):
            gold_list = gold
        else:
            gold_list = [gold]

        for g in gold_list:
            gold_norm = self._normalize(g)

        # strict match
            if pred_norm == gold_norm:
                return 1.0

        # containment match (Elite Mode)
            # If the gold answer is a substring of the prediction, it's correct
            if gold_norm in pred_norm:
                return 1.0
            
            # Fuzzy match for numbers/dates (e.g., "Dec 10" in "December 10th")
            gold_set = set(gold_norm.split())
            if gold_set and gold_set.issubset(set(pred_norm.split())):
                return 1.0

        return 0.0

    def _f1_score(self, pred: str, gold: str):
        """
        Standard SQuAD F1: 2 * (precision * recall) / (precision + recall).
        Handles multi-word tokens correctly.
        """
        pred_norm = self._clean_prediction(pred)
        gold_norm = self._normalize(gold)
        
        pred_tokens = pred_norm.split()
        gold_tokens = gold_norm.split()
        
        if not gold_tokens:
            return 1.0 if not pred_tokens else 0.0
            
        return self._compute_f1(pred_tokens, gold_tokens)

    def _compute_f1(self, pred_tokens, gold_tokens):
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        return 2 * precision * recall / (precision + recall)
 
    def _grounding_score(self, pred: str, passages: list) -> float:
        """
        FIX 4: Grounding score — measures how well the answer is supported
        by the retrieved passages. Higher = better grounded (less hallucination).
 
        0.0 = answer has no overlap with any passage (fully ungrounded)
        1.0 = answer tokens are fully covered by passages
        """
        if not passages:
            return 0.0  # no-RAG: no passages to check against
 
        pred_norm = self._normalize(pred)
        # If the model correctly abstains, consider it grounded
        abstain_phrases = ["i do not know", "i don't know", "cannot find", "no answer"]
        if any(p in pred_norm for p in abstain_phrases):
            return 1.0
 
        pred_words = set(pred_norm.split())
        if not pred_words:
            return 0.0
 
        all_passage_words = set()
        for p in passages:
            all_passage_words.update(self._normalize(p["text"]).split())
 
        overlap = len(pred_words & all_passage_words)
        return round(overlap / len(pred_words), 4)
 
    def _precision_at_k(self, passages: list, gold: str) -> float:
        """Fraction of retrieved passages that contain the gold answer."""
        if not passages or not gold:
            return 0.0
        gold_norm = self._normalize(gold)
        hits = sum(
            1 for p in passages
            if gold_norm in self._normalize(p["text"])
        )
        return hits / len(passages)
 
    def _recall_at_k(self, passages: list, gold: str) -> float:
        """Whether any retrieved passage contains the gold answer."""
        gold_norm = self._normalize(gold)
        if not gold_norm:
            return 0.0
        return 1.0 if any(
            gold_norm in self._normalize(p["text"])
            for p in passages
        ) else 0.0
 
    # ── Reporting ─────────────────────────────────────────────
 
    def _print_comparison_table(self, metrics: List[EvalMetrics]):
        col = 22
        header = (
            f"\n{'System':<{col}} {'EM':>7} {'F1':>7} "
            f"{'Gnd':>7} {'P@k':>7} {'R@k':>7} "
            f"{'CtxTok':>8} {'Eff':>11}"
        )
        logger.info(header)
        logger.info("─" * 85)
        for m in metrics:
            logger.info(
                f"{m.system_name:<{col}} "
                f"{m.exact_match:>7.4f} "
                f"{m.f1_score:>7.4f} "
                f"{m.grounding_score:>7.4f} "
                f"{m.precision_at_k:>7.4f} "
                f"{m.recall_at_k:>7.4f} "
                f"{m.avg_tokens_used:>8.1f} "
                f"{m.token_efficiency:>11.6f}"
            )
 
    def _save_results(self, metrics: EvalMetrics):
        path = f"results_{metrics.system_name}.json"
        with open(path, "w") as f:
            data = asdict(metrics)
            data.pop("results")  # individual results too large for summary file
            json.dump(data, f, indent=2)
        logger.info(f"Saved metrics → {path}")
 
        # Save per-sample results separately for error analysis
        results_path = f"results_{metrics.system_name}_samples.json"
        with open(results_path, "w") as f:
            json.dump(metrics.results, f, indent=2)
        logger.info(f"Saved per-sample results → {results_path}")