import os
import sys
import json
import gc
import time
import re
import string
import numpy as np
from collections import Counter
from loguru import logger
from datasets import load_dataset
from tqdm import tqdm

sys.path.append(os.getcwd())   # ensures local imports work

from config import config
from pipeline import TEARPipeline

# ============================================================
# METRIC FUNCTIONS (Exact Match, F1)
# ============================================================
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        return re.sub(r'[^\w\s]', '', text)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def exact_match(pred, gold):
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    return int(pred_norm == gold_norm or gold_norm in pred_norm or pred_norm in gold_norm)

def f1_score(pred, gold):
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)

def compute_metrics(pred, answers):
    if isinstance(answers, str):
        answers = [answers]
    em = max(exact_match(pred, ans) for ans in answers)
    f1 = max(f1_score(pred, ans) for ans in answers)
    return em, f1

# ============================================================
# ROBUST DATASET LOADER (SQuAD v2 + TriviaQA)
# ============================================================
def load_qa_samples(n_samples=20, seed=42):
    np.random.seed(seed)
    logger.info("Loading SQuAD v2 and TriviaQA...")

    # SQuAD v2
    squad = load_dataset("squad_v2", split="validation")
    logger.info(f"SQuAD v2 size: {len(squad)}")

    # TriviaQA (use validation; fallback to train if needed)
    try:
        trivia = load_dataset("trivia_qa", "rc", split="validation")
        logger.info(f"TriviaQA validation size: {len(trivia)}")
    except Exception:
        logger.warning("TriviaQA validation not found, using train split")
        trivia = load_dataset("trivia_qa", "rc", split="train")
        logger.info(f"TriviaQA train size: {len(trivia)}")

    samples = []

    # ---- SQuAD v2 samples (first n_samples//2) ----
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
    logger.info(f"SQuAD contributed {len(samples)} samples")

    # ---- TriviaQA samples (fill up to n_samples) ----
    for item in trivia:
        if len(samples) >= n_samples:
            break

        question = item.get("question", "").strip()
        # Extract context from entity_pages.wiki_context
        entity_pages = item.get("entity_pages", {})
        wiki_contexts = entity_pages.get("wiki_context", [])
        if not wiki_contexts:
            continue
        context = wiki_contexts[0].strip()

        # Extract answer aliases
        answer_data = item.get("answer", {})
        if isinstance(answer_data, dict):
            aliases = answer_data.get("aliases", [])
            if aliases:
                answer = aliases   # list of possible answers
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

# ============================================================
# MAIN EVALUATION (Manual Loop)
# ============================================================
def run_evaluation():
    logger.info("Initializing TEAR Pipeline...")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 1. Load dataset
    dataset = load_qa_samples(n_samples=20)
    if not dataset:
        logger.error("No samples loaded. Exiting.")
        return

    # 2. Initialize pipeline
    try:
        config.llm_load_in_4bit = True
        config.llm_device_map = "auto"

        pipeline = TEARPipeline(config)

        # Index contexts
        contexts = [d["context"] for d in dataset]
        doc_ids = [f"doc_{i}" for i in range(len(dataset))]
        sources = ["dataset"] * len(dataset)
        logger.info(f"Indexing {len(contexts)} documents...")
        pipeline.retrieval_engine.index_documents(contexts, doc_ids, sources)



        # Quick test on first sample
        test_q = dataset[0]["question"]
        logger.info(f"Testing pipeline with: {test_q[:100]}")
        test_result = pipeline.run(test_q)
        logger.info(f"Test answer: {test_result.answer[:100]}")
    except Exception as e:
        logger.error(f"Pipeline init failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # 3. Manual evaluation loop
    results = []
    total_em = 0.0
    total_f1 = 0.0
    total_latency = 0.0
    total_context_tokens = 0

    logger.info(f"Starting evaluation on {len(dataset)} samples...")
    for idx, sample in enumerate(tqdm(dataset)):
        question = sample["question"]
        ground_truth = sample["answer"]

        try:
            start_time = time.time()
            output = pipeline.run(question)
            latency = time.time() - start_time

            predicted = output.answer.strip()
            em, f1 = compute_metrics(predicted, ground_truth)

            total_em += em
            total_f1 += f1
            total_latency += latency
            total_context_tokens += output.tokens_in_context

            results.append({
                "question": question,
                "predicted": predicted,
                "ground_truth": ground_truth,
                "em": em,
                "f1": f1,
                "latency": latency,
                "context_tokens": output.tokens_in_context
            })

            if idx < 3:
                logger.info(f"Sample {idx}: EM={em}, F1={f1:.3f}, Pred={predicted[:80]}")
        except Exception as e:
            logger.error(f"Sample {idx} failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    n = len(results)
    if n == 0:
        logger.error("No samples successfully processed. Check errors above.")
        return

    avg_em = total_em / n
    avg_f1 = total_f1 / n
    avg_latency = total_latency / n
    avg_context_tokens = total_context_tokens / n
    token_efficiency = avg_f1 / avg_context_tokens if avg_context_tokens > 0 else 0.0

    # Print summary
    print("\n" + "="*60)
    print(f"{'System':<15} : tear")
    print(f"{'Samples processed':<15} : {n}/{len(dataset)}")
    print("-"*60)
    print(f"{'Exact Match':<20} : {avg_em:.4f}")
    print(f"{'F1 Score':<20} : {avg_f1:.4f}")
    print(f"{'Avg Latency (s)':<20} : {avg_latency:.3f}")
    print(f"{'Avg Context Tokens':<20} : {avg_context_tokens:.1f}")
    print(f"{'Token Efficiency (F1/tok)':<20} : {token_efficiency:.6f}")
    print("="*60)

    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/tear_eval_final.json", "w") as f:
        json.dump({
            "summary": {
                "exact_match": avg_em,
                "f1": avg_f1,
                "avg_latency_sec": avg_latency,
                "avg_context_tokens": avg_context_tokens,
                "token_efficiency": token_efficiency,
                "samples_processed": n
            },
            "details": results
        }, f, indent=2)

    print("\n✅ Results saved to results/tear_eval_final.json")

if __name__ == "__main__":
    import torch
    run_evaluation()