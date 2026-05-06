"""
AgentArts Memory retrieval and answer generation module for LOCOMO benchmark.

Searches AgentArts Memory per session_id, formats retrieved memories,
calls an LLM to generate answers, and saves results.json.
"""

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm

from agentarts.sdk.memory import MemoryClient, MemorySearchResponse
from agentarts.sdk.memory.inner.config import MemorySearchFilter

from prompts import ANSWER_PROMPT

logger = logging.getLogger(__name__)

EXCLUDE_CATEGORIES: frozenset[int] = frozenset({5})


class AgentArtsSearch:
    """Retrieves memories from AgentArts and generates LLM answers for LOCOMO questions."""

    def __init__(
        self,
        space_id: str,
        client: MemoryClient,
        llm_client: OpenAI,
        model: str,
        top_k: int = 30,
    ) -> None:
        self.space_id = space_id
        self.client = client
        self.llm_client = llm_client
        self.model = model
        self.top_k = top_k

    def process_all_questions(
        self,
        data: list[dict[str, Any]],
        session_map: dict[str, dict[str, dict[str, str]]],
        output_path: str,
        workers: int = 5,
        allow_partial: bool = False,
    ) -> None:
        """Process all LOCOMO conversations: search memories, generate answers, save results.

        Args:
            data: List of LOCOMO dataset items.
            session_map: Mapping of conversation index to speaker session info.
            output_path: Path to write results.json.
            workers: Number of parallel threads per conversation for question processing.
            allow_partial: If False, raise an error when any session has 'partial' status.
        """
        self._check_extraction_status(session_map, allow_partial)

        results = self._load_existing_results(output_path)
        save_lock = threading.Lock()

        expected_category_counts: dict[int, int] = {}

        for idx, item in tqdm(
            enumerate(data), total=len(data), desc="Processing conversations"
        ):
            str_idx = str(idx)

            if str_idx not in session_map:
                logger.warning("Conversation %d has no session_map entry, skipping", idx)
                continue

            if str_idx in results:
                logger.info("Conversation %d already in results, skipping", idx)
                continue

            qa = item["qa"]
            conversation = item["conversation"]
            speaker_a = conversation["speaker_a"]
            speaker_b = conversation["speaker_b"]
            speaker_a_id = f"{speaker_a}_{idx}"
            speaker_b_id = f"{speaker_b}_{idx}"

            qa_filtered = [
                q for q in qa if q.get("category", -1) not in EXCLUDE_CATEGORIES
            ]

            for q in qa_filtered:
                cat = q.get("category", -1)
                expected_category_counts[cat] = expected_category_counts.get(cat, 0) + 1

            logger.info(
                "Conv %d: %d questions (%d after filtering cat 5), speakers=%s/%s",
                idx, len(qa), len(qa_filtered), speaker_a_id, speaker_b_id,
            )

            session_map_entry = session_map[str_idx]
            conv_results = self._process_conversation_questions(
                session_map_entry=session_map_entry,
                speaker_a_id=speaker_a_id,
                speaker_b_id=speaker_b_id,
                qa_filtered=qa_filtered,
                workers=workers,
            )

            with save_lock:
                results[str_idx] = conv_results
                self._save_results(results, output_path)

            logger.info("Conv %d: saved %d answers", idx, len(conv_results))

        self._validate_category_counts(results, expected_category_counts)
        logger.info("All conversations processed. Results saved to %s", output_path)

    def answer_question(
        self,
        session_map_entry: dict[str, dict[str, str]],
        speaker_a_id: str,
        speaker_b_id: str,
        question_item: dict[str, Any],
    ) -> dict[str, Any]:
        """Search memories for both speakers, call LLM, and return a result dict.

        Args:
            session_map_entry: Maps speaker keys to session info for this conversation.
            speaker_a_id: Speaker A key, e.g. 'Caroline_0'.
            speaker_b_id: Speaker B key, e.g. 'Michael_0'.
            question_item: Dict with keys: question, answer, category, evidence, adversarial_answer.

        Returns:
            Result dict with question, ground truth, response, memory details, and timing.
        """
        question = question_item["question"]

        # Search speaker 1 (speaker_a) memories
        speaker_1_session_id = session_map_entry[speaker_a_id]["session_id"]
        speaker_1_memories, num_speaker_1, speaker_1_memory_time = self._search_speaker_memories(
            session_id=speaker_1_session_id,
            query=question,
            speaker_label=speaker_a_id,
        )

        # Search speaker 2 (speaker_b) memories
        speaker_2_session_id = session_map_entry[speaker_b_id]["session_id"]
        speaker_2_memories, num_speaker_2, speaker_2_memory_time = self._search_speaker_memories(
            session_id=speaker_2_session_id,
            query=question,
            speaker_label=speaker_b_id,
        )

        # Build prompt and call LLM
        prompt = ANSWER_PROMPT.format(
            speaker_1_user_id=speaker_a_id.split("_")[0],
            speaker_2_user_id=speaker_b_id.split("_")[0],
            speaker_1_memories=speaker_1_memories,
            speaker_2_memories=speaker_2_memories,
            question=question,
        )

        answer_text, response_time = self._call_llm(prompt)

        return {
            "question": question,
            "answer": question_item["answer"],
            "category": question_item["category"],
            "evidence": question_item.get("evidence", []),
            "adversarial_answer": question_item.get("adversarial_answer", ""),
            "response": answer_text,
            "speaker_1_memories": speaker_1_memories,
            "speaker_2_memories": speaker_2_memories,
            "num_speaker_1_memories": num_speaker_1,
            "num_speaker_2_memories": num_speaker_2,
            "speaker_1_memory_time": speaker_1_memory_time,
            "speaker_2_memory_time": speaker_2_memory_time,
            "response_time": response_time,
        }

    # ==================== Private helpers ====================

    def _format_memories(self, response: MemorySearchResponse) -> tuple[str, int]:
        """Format memory search results into a readable string.

        Args:
            response: MemorySearchResponse from the SDK.

        Returns:
            Tuple of (formatted text, number of results).
        """
        formatted: list[str] = []
        sorted_results = sorted(
            response.results,
            key=lambda x: x.get("score", 0.0),
            reverse=True,
        )
        for item in sorted_results:
            record = item.get("record", {})
            strategy_type = record.get("strategy_type", "unknown")
            content = record.get("content", "")
            score = item.get("score", 0.0)
            formatted.append(f"[{strategy_type}] {content} (score: {score:.4f})")

        text = "\n".join(formatted) if formatted else "No memories found."
        return text, len(response.results)

    def _search_speaker_memories(
        self,
        session_id: str,
        query: str,
        speaker_label: str,
    ) -> tuple[str, int, float]:
        """Search memories for a single speaker with timing and error handling.

        Args:
            session_id: The AgentArts session ID for this speaker.
            query: The question to search for.
            speaker_label: Label for logging (e.g. 'Caroline_0').

        Returns:
            Tuple of (formatted memories text, count, elapsed time in seconds).
        """
        t_start = time.time()
        try:
            search_filter = MemorySearchFilter(
                query=query,
                top_k=self.top_k,
                session_id=session_id,
            )
            resp = self._search_memories_with_retry(search_filter)
            elapsed = time.time() - t_start
            memories_text, count = self._format_memories(resp)

            if count == 0:
                logger.warning(
                    "No memories found for %s (session=%s, query='%s')",
                    speaker_label, session_id, query[:80],
                )

            return memories_text, count, elapsed

        except Exception:
            elapsed = time.time() - t_start
            logger.exception(
                "Memory search failed for %s (session=%s)", speaker_label, session_id,
            )
            return "No memories found.", 0, elapsed

    def _call_llm(self, prompt: str) -> tuple[str, float]:
        """Call the LLM and return the answer text with timing.

        Args:
            prompt: The formatted prompt string.

        Returns:
            Tuple of (answer text, elapsed time in seconds).
        """
        t_start = time.time()
        try:
            response = self._llm_call_with_retry(prompt)
            elapsed = time.time() - t_start
            answer_text = response.choices[0].message.content or ""
            return answer_text, elapsed
        except Exception:
            elapsed = time.time() - t_start
            logger.exception("LLM call failed after retries")
            return "", elapsed

    def _process_conversation_questions(
        self,
        session_map_entry: dict[str, dict[str, str]],
        speaker_a_id: str,
        speaker_b_id: str,
        qa_filtered: list[dict[str, Any]],
        workers: int,
    ) -> list[dict[str, Any]]:
        """Process all questions for a single conversation in parallel.

        Args:
            session_map_entry: Session info for this conversation's speakers.
            speaker_a_id: Speaker A key.
            speaker_b_id: Speaker B key.
            qa_filtered: List of question items (category 5 already excluded).
            workers: Number of parallel worker threads.

        Returns:
            List of result dicts, one per question.
        """
        results: list[dict[str, Any]] = [{}] * len(qa_filtered)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_pos = {
                executor.submit(
                    self.answer_question,
                    session_map_entry,
                    speaker_a_id,
                    speaker_b_id,
                    q_item,
                ): pos
                for pos, q_item in enumerate(qa_filtered)
            }

            for future in tqdm(
                as_completed(future_to_pos),
                total=len(future_to_pos),
                desc="Answering questions",
                leave=False,
            ):
                pos = future_to_pos[future]
                try:
                    results[pos] = future.result()
                except Exception:
                    logger.exception("Failed to answer question at position %d", pos)
                    q_item = qa_filtered[pos]
                    results[pos] = {
                        "question": q_item.get("question", ""),
                        "answer": q_item.get("answer", ""),
                        "category": q_item.get("category", -1),
                        "evidence": q_item.get("evidence", []),
                        "adversarial_answer": q_item.get("adversarial_answer", ""),
                        "response": "",
                        "speaker_1_memories": "No memories found.",
                        "speaker_2_memories": "No memories found.",
                        "num_speaker_1_memories": 0,
                        "num_speaker_2_memories": 0,
                        "speaker_1_memory_time": 0.0,
                        "speaker_2_memory_time": 0.0,
                        "response_time": 0.0,
                    }

        return results

    @staticmethod
    def _check_extraction_status(
        session_map: dict[str, dict[str, dict[str, str]]],
        allow_partial: bool,
    ) -> None:
        """Validate that all sessions have completed extraction.

        Args:
            session_map: The session map to check.
            allow_partial: If True, log warnings instead of raising.

        Raises:
            RuntimeError: If any session is 'partial' and allow_partial is False.
        """
        partial_sessions: list[str] = []
        for conv_idx, speakers in session_map.items():
            for speaker_key, info in speakers.items():
                if info.get("status") == "partial":
                    partial_sessions.append(f"{speaker_key} (conv {conv_idx})")

        if partial_sessions:
            msg = (
                f"{len(partial_sessions)} session(s) have partial extraction: "
                f"{', '.join(partial_sessions[:5])}"
                + ("..." if len(partial_sessions) > 5 else "")
            )
            if not allow_partial:
                raise RuntimeError(
                    f"{msg}. Set allow_partial=True to proceed anyway."
                )
            logger.warning("%s. Proceeding with allow_partial=True.", msg)

    @staticmethod
    def _load_existing_results(output_path: str) -> dict[str, list[dict[str, Any]]]:
        """Load existing results file for incremental processing.

        Args:
            output_path: Path to the results JSON file.

        Returns:
            Existing results dict, or empty dict if file does not exist.
        """
        path = Path(output_path)
        if path.exists():
            try:
                content = path.read_text(encoding="utf-8")
                loaded = json.loads(content)
                logger.info("Loaded %d existing conversations from %s", len(loaded), output_path)
                return loaded
            except (json.JSONDecodeError, OSError):
                logger.warning("Failed to load existing results from %s, starting fresh", output_path)
        return {}

    @staticmethod
    def _save_results(
        results: dict[str, list[dict[str, Any]]],
        output_path: str,
    ) -> None:
        """Persist results to JSON file.

        Args:
            results: The full results dict to save.
            output_path: Target file path.
        """
        path = Path(output_path)
        path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def _validate_category_counts(
        results: dict[str, list[dict[str, Any]]],
        expected_counts: dict[int, int],
    ) -> None:
        """Warn if actual category counts in results differ from expected.

        Args:
            results: The full results dict.
            expected_counts: Expected counts per category from the dataset.
        """
        actual_counts: dict[int, int] = {}
        for conv_results in results.values():
            for item in conv_results:
                cat = item.get("category", -1)
                actual_counts[cat] = actual_counts.get(cat, 0) + 1

        for cat, expected in sorted(expected_counts.items()):
            actual = actual_counts.get(cat, 0)
            if actual != expected:
                logger.warning(
                    "Category %d count mismatch: expected %d, got %d",
                    cat, expected, actual,
                )

    # ==================== Retry-wrapped external calls ====================

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _search_memories_with_retry(
        self,
        search_filter: MemorySearchFilter,
    ) -> MemorySearchResponse:
        """Search memories with retry logic."""
        return self.client.search_memories(self.space_id, filters=search_filter)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _llm_call_with_retry(self, prompt: str) -> Any:
        """Call the LLM with retry logic."""
        return self.llm_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": prompt}],
            temperature=0.0,
        )
