import os
import sys
import json
import gc
import torch
import numpy as np
from loguru import logger
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from pipeline import TEARPipeline
from modules.evaluator import TEAREvaluator

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def load_qa_samples(n_samples=10, seed=42):
    np.random.seed(seed)
    logger.info("Loading SQuAD v2 and TriviaQA...")

    # SQuAD v2
    squad = load_dataset("squad_v2", split="validation")
    logger.info(f"SQuAD v2 size: {len(squad)}")

    # TriviaQA
    try:
        trivia = load_dataset("trivia_qa", "rc", split="validation")
        logger.info(f"TriviaQA validation size: {len(trivia)}")
    except Exception:
        logger.warning("TriviaQA validation not found, using train split")
        trivia = load_dataset("trivia_qa", "rc", split="train")
        logger.info(f"TriviaQA train size: {len(trivia)}")

    samples = []

    # ---- SQuAD v2 samples ----
    for item in squad:
        if len(samples) >= n_samples // 2:
            break
        question = item.get("question", "").strip()
        context = item.get("context", "").strip()
        answers = item.get("answers", {}).get("text", [])

        if not question or not context:
            continue

        if answers:
            answer = answers[0]
            is_impossible = False
        else:
            answer = "I do not know"
            is_impossible = True

        samples.append({
            "question": question,
            "context": context,
            "answer": answer,
            "is_impossible": is_impossible
        })

    # ---- TriviaQA samples ----
    for item in trivia:
        if len(samples) >= n_samples:
            break

        question = item.get("question", "").strip()
        entity_pages = item.get("entity_pages", {})
        wiki_contexts = entity_pages.get("wiki_context", [])
        if not wiki_contexts:
            continue
        context = wiki_contexts[0].strip()

        answer_data = item.get("answer", {})
        if isinstance(answer_data, dict):
            aliases = answer_data.get("aliases", [])
            if aliases:
                answer = aliases
            elif "value" in answer_data:
                answer = [answer_data["value"]]
            else:
                continue
        else:
            answer = [str(answer_data)] if answer_data else []
            if not answer:
                continue

        if not question or not context:
            continue

        samples.append({
            "question": question,
            "context": context,
            "answer": answer,
            "is_impossible": False
        })

    samples = samples[:n_samples]
    logger.info(f"Total loaded samples: {len(samples)} (target {n_samples})")
    
    # Preview
    print("\n=== Sample Preview ===")
    for i in range(min(3, len(samples))):
        q = samples[i]['question'][:80]
        print(f"{i}: {q}...")
    print("=====================\n")
    return samples

def run_comparison():
    logger.info("Loading dataset...")
    # ---- Use only 10 samples ----
    dataset = load_qa_samples(n_samples=50)
    if not dataset:
        return

    # ---- Optimized TEAR config ----
    config.llm_model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
    config.llm_load_in_4bit = True
    config.llm_load_in_8bit = False
    config.llm_device_map = "cuda:0"
    #config.llm_max_new_tokens = 128

    # ---- Create pipeline ----
    pipeline = TEARPipeline(config)
    
    # SAFETY: Use a temporary path for evaluation samples to avoid overwriting production index
    eval_temp_path = "data/eval_temp_index"
    pipeline.retrieval_engine.config.faiss_index_path = eval_temp_path
    
    contexts = [d["context"] for d in dataset]
    doc_ids = [f"doc_{i}" for i in range(len(dataset))]
    sources = ["dataset"] * len(dataset)
    
    logger.info(f"Indexing {len(contexts)} evaluation samples to safely isolated path: {eval_temp_path}")
    pipeline.retrieval_engine.index_documents(contexts, doc_ids, sources)
    


    # ---- Evaluate TEAR ----
    evaluator = TEAREvaluator(pipeline)
    tear_metrics = evaluator.evaluate(dataset, system="tear", n_samples=len(dataset))

    # ---- Standard RAG baseline ----
    original_budget = config.token_budget
    original_compression = config.compression_ratio
    config.token_budget = 999999
    config.compression_ratio = 1.0  # no compression
    rag_metrics = evaluator.evaluate(dataset, system="standard_rag", n_samples=len(dataset))
    config.token_budget = original_budget
    config.compression_ratio = original_compression

    # ---- Print comparison ----
    print("\n" + "="*70)
    print(f"{'Metric':<20} {'Standard RAG':>15} {'TEAR (Optimized)':>18} {'Δ':>10}")
    print("-"*70)
    print(f"{'Exact Match':<20} {rag_metrics.exact_match:>15.4f} {tear_metrics.exact_match:>18.4f} {tear_metrics.exact_match - rag_metrics.exact_match:>+10.4f}")
    print(f"{'F1 Score':<20} {rag_metrics.f1_score:>15.4f} {tear_metrics.f1_score:>18.4f} {tear_metrics.f1_score - rag_metrics.f1_score:>+10.4f}")
    print(f"{'Grounding':<20} {rag_metrics.grounding_score:>15.4f} {tear_metrics.grounding_score:>18.4f} {tear_metrics.grounding_score - rag_metrics.grounding_score:>+10.4f}")
    print(f"{'Avg Latency (s)':<20} {rag_metrics.avg_latency:>15.3f} {tear_metrics.avg_latency:>18.3f} {tear_metrics.avg_latency - rag_metrics.avg_latency:>+10.3f}")
    print(f"{'Avg Context Tokens':<20} {rag_metrics.avg_tokens_used:>15.1f} {tear_metrics.avg_tokens_used:>18.1f} {tear_metrics.avg_tokens_used - rag_metrics.avg_tokens_used:>+10.1f}")
    print(f"{'Token Efficiency':<20} {rag_metrics.token_efficiency:>15.6f} {tear_metrics.token_efficiency:>18.6f} {tear_metrics.token_efficiency - rag_metrics.token_efficiency:>+10.6f}")
    print("="*70)

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/comparison.json", "w") as f:
        json.dump({
            "standard_rag": {
                "exact_match": rag_metrics.exact_match,
                "f1": rag_metrics.f1_score,
                "latency": rag_metrics.avg_latency,
                "tokens": rag_metrics.avg_tokens_used,
            },
            "tear_optimized": {
                "exact_match": tear_metrics.exact_match,
                "f1": tear_metrics.f1_score,
                "latency": tear_metrics.avg_latency,
                "tokens": tear_metrics.avg_tokens_used,
            }
        }, f, indent=2)
    print("\n✅ Comparison saved to results/comparison.json")

if __name__ == "__main__":
    run_comparison()