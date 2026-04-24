# ============================================================
# TEAR - System Configuration (LATENCY-OPTIMIZED + FEEDBACK)
# ============================================================

import os
from dotenv import load_dotenv
from dataclasses import dataclass, field
from typing import Optional

load_dotenv()

@dataclass
class TEARConfig:
    # ── LLM Backend ──────────────────────────────────────────
    llm_model_id: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    llm_load_in_4bit: bool = True           # RE-ENABLED for RTX 5060 optimization
    llm_load_in_8bit: bool = False
    llm_max_new_tokens: int = 512           # Allow for detailed answers
    llm_temperature: float = 0.0           # Greedy mode to prevent irrelevant "extra" info
    llm_device_map: str = "auto"            # Force GPU prioritization

    # ── Embedding Model ───────────────────────────────────────
    embed_model_id: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_batch_size: int = 64

    # ── Vector Stores ─────────────────────────────────────────
    vector_store: str = "faiss"
    faiss_index_path: str = "data/faiss_index"
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection: str = "tear_docs"

    # ── Retrieval ─────────────────────────────────────────────
    use_hybrid: bool = True
    hybrid_alpha: float = 0.6              # Expertly balanced for high trivia recall
    min_k: int = 4                         # High base context
    max_k: int = 25                        # Large window for deep search

    # ── Complexity Estimator ──────────────────────────────────
    spacy_model: str = "en_core_web_sm"
    complexity_thresholds: tuple = (0.35, 0.65)
    k_simple: int = 4                      # Higher base k
    k_moderate: int = 8                    # Higher moderate k
    k_complex: int = 14                    # Higher complex k

    # ── Token Budget ──────────────────────────────────────────
    token_budget: int = 2048               # Increased for fuller context
    rerank_top_n: int = 10                 # Reduced from 20

    # ── Redundancy Filtering ──────────────────────────────────
    redundancy_threshold: float = 0.75

    # ── Context Compression ───────────────────────────────────
    compression_ratio: float = 0.6
    min_sentence_tokens: int = 10

    # ── Datasets ──────────────────────────────────────────────
    datasets_to_load: list = field(default_factory=lambda: [
        "natural_questions", "trivia_qa", "squad_v2"
    ])
    max_docs_per_dataset: Optional[int] = 200000

    # ── Query Routing ─────────────────────────────────────────
    route_simple_to_llm: bool = True
    confidence_threshold: float = 0.70

    # ── Feedback Loop ─────────────────────────────────────────
    enable_feedback_loop: bool = False     # DISABLED for eval stability
    feedback_min_f1: float = 0.20          # Lower threshold = fewer retries (only very bad answers)
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: list = field(default_factory=lambda: ["http://localhost:3000"])

    # ── HuggingFace ───────────────────────────────────────────
    hf_token: Optional[str] = field(
        default_factory=lambda: os.getenv("HF_TOKEN")
    )

config = TEARConfig()