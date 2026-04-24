"""
TEAR — Module 9: LLM Generation
Uses Llama-3-8B-Instruct with 4-bit quantization via bitsandbytes.
Accepts optimized context from the TEAR pipeline and generates answers.
"""

import time
import torch
from typing import Optional
from dataclasses import dataclass

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from loguru import logger


@dataclass
class GenerationResult:
    answer: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    model_id: str


def extract_span_from_context(answer, context):
    import re
    answer_words = answer.lower().split()
    context_words = context.lower().split()

    best_span = ""
    best_score = 0

    for i in range(len(context_words)):
        for j in range(i + 1, min(i + 15, len(context_words))):
            span = context_words[i:j]
            overlap = len(set(span) & set(answer_words)) / max(len(answer_words), 1)
            # Penalty for length to force shortest correct span
            score = overlap - (len(span) * 0.01)

            if score > best_score:
                best_score = score
                best_span = " ".join(span)

    # Final cleanup of the span
    if best_score > 0.5:
        # Strip trailing punctuation and retrieval artifacts
        best_span = re.sub(r'^\[.*?\]\s*', '', best_span) # remove leading [passage 1]
        best_span = best_span.strip(".,!?;:\"'()[]")
        return best_span
    return answer


class LLMGenerator:
    """
    Llama-3-8B-Instruct generation module.

    Features:
    - 4-bit NF4 quantization (fits ~6GB VRAM)
    - Chat template formatting (Llama-3 instruct format)
    - Token usage tracking
    - Streaming support
    """

    SYSTEM_PROMPT = """You are a context-grounded QA system.

Rules:
- Answer using ONLY the provided context
- Be concise but COMPLETE
- Include the key information required by the question
- DO NOT hallucinate or add outside knowledge
- DO NOT copy irrelevant sentences

Answer style:
- Factoid → short phrase (1–5 words)
- Definition → clear short explanation (5–20 words)
- Description → one precise sentence

Examples:
Q: What is machine learning?
A: a field of artificial intelligence that enables systems to learn from data

Q: Who wrote Hamlet?
A: William Shakespeare

If the answer is not present in the context, output:
I do not know
"""

    DIRECT_PROMPT = """You are a factual QA assistant.

Rules:
- Answer ONLY if you are confident
- Keep answer short and precise
- No explanations unless required
- Prefer short factual phrases

If unsure, output:
I do not know
""" 

    def __init__(self, config):
        self.config = config
        self.model_id = config.llm_model_id
        self._load_model()

    def _load_model(self):
        import torch
        from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM

        logger.info(f"Loading LLM: {self.model_id}")
        use_4bit = getattr(self.config, "llm_load_in_4bit", False)
        use_8bit = getattr(self.config, "llm_load_in_8bit", False)

        # Quantization config
        bnb_config = None
        if use_4bit:
            logger.info("Using 4-bit NF4 quantization (bitsandbytes)...")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,  # Match torch_dtype
                bnb_4bit_use_double_quant=True,
                llm_int8_enable_fp32_cpu_offload=True, # Critical for 8GB VRAM stability
            )
        elif use_8bit:
            logger.info("Using 8-bit quantization...")
            bnb_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            token=self.config.hf_token,
            trust_remote_code=True,
        )

        # Implementation for RTX 5060 (8GB VRAM) + 16GB RAM
        # We define a strict max_memory map to prevent over-allocation crashes
        device_map = getattr(self.config, "llm_device_map", "auto")
        
        # Max memory map (leave 1GB GPU for system, 2GB RAM for system)
        max_memory = {0: "7GiB", "cpu": "14GiB"}
        
        model_kwargs = dict(
            device_map=device_map,
            max_memory=max_memory,
            token=self.config.hf_token,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            offload_folder="offload_cache",
        )
        
        if bnb_config:
            model_kwargs["quantization_config"] = bnb_config

        # Ensure offload folder exists
        import os
        os.makedirs("offload_cache", exist_ok=True)

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, **model_kwargs
        )

        self.model.eval()
        logger.info(f"LLM loaded successfully ({device_map} mode with memory mapping)")

    def generate(
        self,
        query: str,
        context: str,
        max_new_tokens: Optional[int] = None,
        is_direct: bool = False,
    ) -> GenerationResult:
        max_tokens = max_new_tokens or self.config.llm_max_new_tokens

        # Use a completely different prompt for Direct Knowledge route
        current_system_prompt = self.DIRECT_PROMPT if is_direct else self.SYSTEM_PROMPT

        messages = [
            {"role": "system", "content": current_system_prompt},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {query}\n\n"
                    f"Answer:"
                )
            }
        ]

        input_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            input_text, return_tensors="pt",
            truncation=True, max_length=4096
        ).to(self.model.device)

        prompt_token_count = inputs["input_ids"].shape[1]

        start = time.time()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=self.config.llm_temperature,
                do_sample=self.config.llm_temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )
        latency = time.time() - start

        new_token_ids = output_ids[0][prompt_token_count:]
        raw_answer = self.tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()

        # Remove common prefixes like "the answer is"
        prefixes = ["the answer is ", "answer: ", "based on the context, "]
        for p in prefixes:
            if raw_answer.lower().startswith(p):
                raw_answer = raw_answer[len(p):].strip()

        # 🔥 Strip out Citation Headers (e.g., "[passage 1 | source: ...]")
        import re
        raw_answer = re.sub(r'\[passage \d+.*?\]', '', raw_answer, flags=re.IGNORECASE).strip()

        # 🔥 Enforce extractive span from context (User instruction ✅ 2)
        # 🔥 Step 1: If model already grounded → keep it
        if raw_answer.lower() in context.lower():
            answer = raw_answer

        # 🔥 Step 2: Try extracting best span
        else:
            extracted = extract_span_from_context(raw_answer, context)

            # If extraction works → use it
            if extracted != raw_answer:
                answer = extracted
            else:
                # 🔥 Step 3: fallback to model answer (IMPORTANT)
                answer = raw_answer

        completion_tokens = len(new_token_ids)

        return GenerationResult(
            answer=answer,
            prompt_tokens=prompt_token_count,
            completion_tokens=completion_tokens,
            total_tokens=prompt_token_count + completion_tokens,
            latency_seconds=round(latency, 3),
            model_id=self.model_id,
        )

    def generate_stream(
        self,
        query: str,
        context: str,
        max_new_tokens: Optional[int] = None,
        is_direct: bool = False,
    ):
        """Streaming generator — yields tokens one-by-one."""
        max_tokens = max_new_tokens or self.config.llm_max_new_tokens

        # Use a completely different prompt for Direct Knowledge route
        current_system_prompt = self.DIRECT_PROMPT if is_direct else self.SYSTEM_PROMPT

        messages = [
            {"role": "system", "content": current_system_prompt},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
            }
        ]

        input_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            input_text, return_tensors="pt", truncation=True, max_length=4096
        ).to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        generation_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=self.config.llm_max_new_tokens,
            temperature=self.config.llm_temperature,
            do_sample=self.config.llm_temperature > 0,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        import threading
        thread = threading.Thread(
            target=self.model.generate, kwargs=generation_kwargs
        )
        thread.start()

        for token in streamer:
            yield token

        thread.join()