"""
TEAR — Dataset Loader
Loads and preprocesses NaturalQuestions, TriviaQA, and SQuAD v2
from HuggingFace datasets into a unified format for indexing.
"""

import hashlib
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from datasets import load_dataset
from loguru import logger
from tqdm import tqdm


@dataclass
class TEARDocument:
    """Unified document format across all datasets."""
    doc_id: str
    text: str
    source: str             # dataset name
    question: str = ""      # associated question (for eval)
    answer: str = ""        # ground truth answer (for eval)


class DatasetLoader:
    """
    Loads NaturalQuestions, TriviaQA, SQuAD v2 and returns:
    1. A flat list of TEARDocuments for indexing
    2. A QA pair list for evaluation
    """

    DATASET_CONFIGS = {
        "natural_questions": {
            "path": "google-research-datasets/natural_questions",
            "name": "default",
            "split": "train",
        },
        "trivia_qa": {
            "path": "mandarjoshi/trivia_qa",
            "name": "rc.wikipedia",
            "split": "train",
        },
        "squad_v2": {
            "path": "rajpurkar/squad_v2",
            "name": None,
            "split": "train",
        },
    }

    def __init__(self, config):
        self.config = config
        self.max_docs = config.max_docs_per_dataset

    def load_all(self) -> Tuple[List[TEARDocument], List[Dict]]:
        """
        Load all configured datasets.

        Returns:
            documents: flat list of TEARDocument for indexing
            qa_pairs:  list of {question, answer, source} for evaluation
        """
        all_documents = []
        all_qa_pairs = []

        for dataset_name in self.config.datasets_to_load:
            logger.info(f"Loading dataset: {dataset_name}")
            docs, qa = self._load_dataset(dataset_name)
            all_documents.extend(docs)
            all_qa_pairs.extend(qa)
            logger.info(
                f"  {dataset_name}: {len(docs)} docs, {len(qa)} QA pairs"
            )

        # Deduplicate documents by text hash
        all_documents = self._deduplicate(all_documents)
        logger.info(f"Total unique documents: {len(all_documents)}")
        return all_documents, all_qa_pairs

    def _load_dataset(
        self, name: str
    ) -> Tuple[List[TEARDocument], List[Dict]]:
        cfg = self.DATASET_CONFIGS[name]

        # Use streaming for massive datasets to avoid 40GB+ downloads
        use_streaming = name in ["natural_questions", "trivia_qa"]
        
        logger.info(f"  Fetching dataset {name} (streaming={use_streaming})...")
        dataset = load_dataset(
            cfg["path"],
            cfg["name"],
            split=cfg["split"],
            streaming=use_streaming,
        )

        # Limit for indexing
        if self.max_docs:
            if use_streaming:
                dataset = dataset.take(self.max_docs)
            elif len(dataset) > self.max_docs:
                dataset = dataset.select(range(self.max_docs))

        if name == "natural_questions":
            return self._parse_nq(dataset)
        elif name == "trivia_qa":
            return self._parse_triviaqa(dataset)
        elif name == "squad_v2":
            return self._parse_squad(dataset)
        else:
            raise ValueError(f"Unknown dataset: {name}")

    # ── NaturalQuestions ──────────────────────────────────────

    def _parse_nq(
        self, dataset
    ) -> Tuple[List[TEARDocument], List[Dict]]:
        documents = []
        qa_pairs = []

        for item in tqdm(dataset, desc="NaturalQuestions", total=self.max_docs):
            question = item.get("question", {})
            if isinstance(question, dict):
                q_text = question.get("text", "")
            else:
                q_text = str(question)

            # Extract long answer context
            annotations = item.get("annotations", {})
            long_answers = annotations.get("long_answer", [{}])
            context = ""

            # Standard HF format for NQ can be tricky - handle both dict-of-lists and list-of-dicts
            la = {}
            if isinstance(long_answers, list) and len(long_answers) > 0:
                la = long_answers[0]
            elif isinstance(long_answers, dict):
                la = long_answers

            start = la.get("start_byte", -1)
            end = la.get("end_byte", -1)
            
            # Handle list-of-values (batched) format
            if isinstance(start, list) and len(start) > 0: start = start[0]
            if isinstance(end, list) and len(end) > 0: end = end[0]

            document_html = item.get("document", {}).get("html", "")
            if document_html and isinstance(start, int) and isinstance(end, int) and end > start:
                # Strip HTML tags
                import re
                raw = document_html[start:end]
                context = re.sub(r'<[^>]+>', ' ', raw).strip()
                context = re.sub(r'\s+', ' ', context)[:1000]  # cap length

            # Short answers
            short_answers = annotations.get("short_answers", [[]])
            sa_data = {}
            if isinstance(short_answers, list) and len(short_answers) > 0:
                sa_data = short_answers[0]
            elif isinstance(short_answers, dict):
                sa_data = short_answers

            # Get text from short answer data
            sa_texts = sa_data.get("text", [])
            if isinstance(sa_texts, list) and len(sa_texts) > 0:
                answer = sa_texts[0]
            elif isinstance(sa_texts, str):
                answer = sa_texts
            else:
                answer = ""

            if context and q_text:
                doc_id = self._make_id("nq", q_text)
                documents.append(TEARDocument(
                    doc_id=doc_id,
                    text=context,
                    source="natural_questions",
                    question=q_text,
                    answer=answer,
                ))
                qa_pairs.append({
                    "question": q_text,
                    "answer": answer,
                    "context_doc_id": doc_id,
                    "source": "natural_questions",
                })

        return documents, qa_pairs

    # ── TriviaQA ──────────────────────────────────────────────

    def _parse_triviaqa(
        self, dataset
    ) -> Tuple[List[TEARDocument], List[Dict]]:
        documents = []
        qa_pairs = []

        for item in tqdm(dataset, desc="TriviaQA", total=self.max_docs):
            question = item.get("question", "")
            answer_data = item.get("answer", {})
            answer = answer_data.get("value", "") if isinstance(answer_data, dict) else ""

            # Extract Wikipedia context passages
            entity_pages = item.get("entity_pages", {})
            wiki_contexts = entity_pages.get("wiki_context", [])
            if isinstance(wiki_contexts, str):
                wiki_contexts = [wiki_contexts]

            for ctx in wiki_contexts[:2]:  # max 2 passages per question
                if ctx and len(ctx.split()) > 20:
                    doc_id = self._make_id("tqa", ctx[:50])
                    documents.append(TEARDocument(
                        doc_id=doc_id,
                        text=ctx[:1000],
                        source="trivia_qa",
                        question=question,
                        answer=answer,
                    ))

            if question and answer:
                qa_pairs.append({
                    "question": question,
                    "answer": answer,
                    "source": "trivia_qa",
                })

        return documents, qa_pairs

    # ── SQuAD v2 ─────────────────────────────────────────────

    def _parse_squad(
        self, dataset
    ) -> Tuple[List[TEARDocument], List[Dict]]:
        documents = []
        qa_pairs = []
        seen_contexts = set()

        for item in tqdm(dataset, desc="SQuAD v2", total=self.max_docs):
            context = item.get("context", "")
            question = item.get("question", "")
            answers_data = item.get("answers", {})
            answer_texts = answers_data.get("text", [])
            answer = answer_texts[0] if answer_texts else ""

            if context and context not in seen_contexts:
                seen_contexts.add(context)
                doc_id = self._make_id("squad", context[:50])
                documents.append(TEARDocument(
                    doc_id=doc_id,
                    text=context[:1000],
                    source="squad_v2",
                    question=question,
                    answer=answer,
                ))

            if question:
                qa_pairs.append({
                    "question": question,
                    "answer": answer,
                    "source": "squad_v2",
                    "is_impossible": not bool(answer_texts),
                })

        return documents, qa_pairs

    # ── Utilities ─────────────────────────────────────────────

    def _make_id(self, prefix: str, text: str) -> str:
        h = hashlib.md5(text.encode()).hexdigest()[:8]
        return f"{prefix}_{h}"

    def _deduplicate(self, docs: List[TEARDocument]) -> List[TEARDocument]:
        seen = set()
        unique = []
        for doc in docs:
            h = hashlib.md5(doc.text.encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique.append(doc)
        return unique
