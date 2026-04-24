"""
TEAR Shared Types
Used to break circular imports between pipeline and modules.
"""
from dataclasses import dataclass, field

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
