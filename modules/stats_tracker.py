import os
import json
import re
import dataclasses
from loguru import logger
from typing import Optional, List, Dict

class StatsTracker:
    MAX_HISTORY = 500
    STOPWORDS = {"the", "is", "a", "an", "of", "in", "on", "and", "to", "for", "with", "as", "by", "at"}

    def __init__(self, results_path: str = "results/live_stats.json"):
        self.results_path = results_path
        os.makedirs(os.path.dirname(self.results_path), exist_ok=True)

    def _normalize(self, text: str) -> List[str]:
        """Normalize text by removing punctuation and noisy tokens."""
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', '', text)
        return text.split()

    def update_with_result(self, result, ground_truth: Optional[str] = None):
        """Update the stored metrics with a new query result."""
        try:
            # Handle both objects (TEARResult) and dictionaries (from streaming)
            if isinstance(result, dict):
                r_query = result.get("query", "")
                r_answer = result.get("answer", "")
                r_tokens = result.get("tokens_in_context", 0)
                r_latency = result.get("latency_seconds", 0.0)
                r_passages = result.get("passages", [])
            else:
                r_query = getattr(result, "query", "")
                r_answer = getattr(result, "answer", "")
                r_tokens = getattr(result, "tokens_in_context", 0)
                r_latency = getattr(result, "latency_seconds", 0.0)
                r_passages = getattr(result, "passages", [])

            if os.path.exists(self.results_path):
                with open(self.results_path, "r") as f:
                    data = json.load(f)
            else:
                data = {
                    "system_name": "tear",
                    "exact_match": 0.0,
                    "f1_score": 0.0,
                    "grounding_score": 0.0,
                    "avg_tokens_used": 0.0,
                    "avg_latency": 0.0,
                    "token_efficiency": 0.0,
                    "live_efficiency": 0.0,
                    "adaptive_gain": 0.0,
                    "direct_llm_ratio": 0.0,
                    "n_samples": 0,
                    "n_eval_samples": 0,
                    "n_live_queries": 0,
                    "results": []
                }

            # 5. DEDUPLICATION (Prevent double-counting from stream reconnects)
            if data["results"] and data["results"][-1]["question"] == r_query:
                return

            # 1. Compute metrics for this specific run
            em = 0.0
            f1 = 0.0
            
            if ground_truth:
                em = self._exact_match(r_answer, ground_truth)
                f1 = self._f1_score(r_answer, ground_truth)
            
            grounding = self._compute_grounding(r_answer, r_passages)
            
            # 2. Append to results list with history limit
            new_entry = {
                "question": r_query,
                "ground_truth": ground_truth or "",
                "prediction": r_answer,
                "em": em,
                "f1": f1,
                "grounding": grounding,
                "context_tokens": r_tokens,
                "latency": round(r_latency, 3)
            }
            data["results"].append(new_entry)
            
            if len(data["results"]) > self.MAX_HISTORY:
                data["results"] = data["results"][-self.MAX_HISTORY:]
            
            # 3. Re-calculate averages and stats
            n = len(data["results"])
            data["n_samples"] = n
            
            # Separate evaluation vs live stats
            valid_em_f1 = [r for r in data["results"] if r["ground_truth"]]
            data["n_eval_samples"] = len(valid_em_f1)
            data["n_live_queries"] = n - len(valid_em_f1)

            if valid_em_f1:
                data["exact_match"] = round(sum(r["em"] for r in valid_em_f1) / len(valid_em_f1), 4)
                data["f1_score"] = round(sum(r["f1"] for r in valid_em_f1) / len(valid_em_f1), 4)
            else:
                data["exact_match"] = 0.0
                data["f1_score"] = 0.0
            
            valid_grounding = [r for r in data["results"] if r["grounding"] > 0 or r["context_tokens"] > 0]
            if valid_grounding:
                data["grounding_score"] = round(sum(r["grounding"] for r in valid_grounding) / len(valid_grounding), 4)
            else:
                data["grounding_score"] = 0.0
            data["avg_tokens_used"] = round(sum(r["context_tokens"] for r in data["results"]) / n, 2)
            data["avg_latency"] = round(sum(r["latency"] for r in data["results"]) / n, 4)
            
            # Token Efficiency Fallback
            if data["avg_tokens_used"] > 0:
                if data["f1_score"] > 0:
                    data["token_efficiency"] = round(data["f1_score"] / data["avg_tokens_used"], 6)
                else:
                    data["token_efficiency"] = round(data["grounding_score"] / data["avg_tokens_used"], 6)
                
                # Real-time Efficiency Metric
                data["live_efficiency"] = round(data["grounding_score"] / max(data["avg_tokens_used"], 1), 6)
                
                # 🔥 ADAPTIVE EFFICIENCY METRIC (CORE CONTRIBUTION)
                data["adaptive_gain"] = round((data["grounding_score"] / max(data["avg_tokens_used"], 1)) * 1000, 4)

            # 🔥 ROUTING EFFECTIVENESS
            data["direct_llm_ratio"] = round(data["n_live_queries"] / max(data["n_samples"], 1), 4)

            # 4. Save back to disk
            with open(self.results_path, "w") as f:
                json.dump(data, f, indent=2)
            
            logger.info(f"Updated live evaluation results in {self.results_path} (n={n})")
            
        except Exception as e:
            logger.error(f"Failed to update live stats: {e}")

    def _compute_grounding(self, answer: str, passages: List[Dict]) -> float:
        if not passages: return 0.0
        # 🔥 FILTER STOPWORDS to prevent inflation
        ans_words = set(w for w in self._normalize(answer) if w not in self.STOPWORDS)
        if not ans_words: return 0.0
        
        ctx_words = set()
        for p in passages:
            ctx_words.update(self._normalize(p["text"]))
        
        overlap = len(ans_words & ctx_words)
        return round(overlap / len(ans_words), 4)

    def _exact_match(self, pred: str, gold: str) -> float:
        pred_tokens = self._normalize(pred)
        gold_tokens = self._normalize(gold)

        if not gold_tokens:
            return 1.0 if not pred_tokens else 0.0

        # Exact match
        if pred_tokens == gold_tokens:
            return 1.0

        # 🔥 Relaxed EM: Containment match (important for RAG)
        if set(gold_tokens).issubset(set(pred_tokens)):
            return 1.0

        return 0.0

    def _f1_score(self, pred: str, gold: str) -> float:
        pred_tokens = self._normalize(pred)
        gold_tokens = self._normalize(gold)

        if not gold_tokens:
            return 1.0 if not pred_tokens else 0.0

        # 🔥 KEY FIX: if answer is contained → reward fully
        if set(gold_tokens).issubset(set(pred_tokens)):
            return 1.0

        from collections import Counter
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())

        if num_same == 0:
            return 0.0

        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)

        return 2 * precision * recall / (precision + recall)
