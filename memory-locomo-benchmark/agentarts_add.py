"""
AgentArts Memory insertion module for LOCOMO benchmark.

Parses LOCOMO conversations, creates dual-perspective sessions in AgentArts Memory,
writes messages, and waits for memory extraction to complete.
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from agentarts.sdk.memory import (
    MemoryClient,
    MemoryListResponse,
    TextMessage,
)
from agentarts.sdk.memory.inner.config import MemoryListFilter

logger = logging.getLogger(__name__)

BATCH_SIZE = 100
SESSION_MAP_FILE = "session_map.json"
MIN_TIMESTAMP_MS = 1735689600000  # 2025-01-01 00:00:00 UTC


class AgentArtsAdd:
    """Handles inserting LOCOMO conversations into AgentArts Memory."""

    def __init__(self, space_id: str, client: MemoryClient) -> None:
        self.space_id = space_id
        self.client = client

    def process_all_conversations(
        self,
        data: list[dict[str, Any]],
        max_samples: int | None = None,
        workers: int = 5,
    ) -> None:
        """Process all LOCOMO conversations: create sessions, write messages, wait for extraction.

        Args:
            data: List of LOCOMO conversation items.
            max_samples: Maximum number of conversations to process (None = all).
            workers: Number of parallel threads for conversation processing.
        """
        items = data[:max_samples] if max_samples is not None else data
        logger.info("Processing %d conversations with %d workers", len(items), workers)

        session_map: dict[str, dict[str, dict[str, str]]] = {}

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_idx = {
                executor.submit(self.process_conversation, item, idx): idx
                for idx, item in enumerate(items)
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()
                    session_map[str(idx)] = result
                    logger.info("Conversation %d processed successfully", idx)
                except Exception:
                    logger.exception("Conversation %d failed", idx)

        self._save_session_map(session_map)
        logger.info("Session map saved to %s", SESSION_MAP_FILE)

        session_map = self.wait_for_extraction(session_map)
        self._save_session_map(session_map)
        logger.info("Extraction complete. Updated session map saved.")

    def process_conversation(self, item: dict[str, Any], idx: int) -> dict[str, dict[str, str]]:
        """Process a single LOCOMO conversation into dual-perspective sessions.

        Args:
            item: A LOCOMO dataset item containing a conversation dict.
            idx: Index of this conversation in the dataset.

        Returns:
            Mapping of speaker keys to session info dicts.
        """
        conversation = item["conversation"]
        speaker_a = conversation["speaker_a"]
        speaker_b = conversation["speaker_b"]

        session_a = self._create_session_with_retry(
            actor_id=f"{speaker_a}_{idx}",
            assistant_id=f"{speaker_b}_{idx}",
        )
        session_b = self._create_session_with_retry(
            actor_id=f"{speaker_b}_{idx}",
            assistant_id=f"{speaker_a}_{idx}",
        )

        logger.info(
            "Conv %d: created sessions %s (A=%s) and %s (B=%s)",
            idx, session_a.id, speaker_a, session_b.id, speaker_b,
        )

        for key in conversation.keys():
            if key in ("speaker_a", "speaker_b") or "date" in key or "timestamp" in key:
                continue

            date_time_key = f"{key}_date_time"
            timestamp_str = conversation.get(date_time_key, "")
            chats = conversation[key]

            if not chats:
                continue

            msgs_a = self._build_messages_for_perspective(
                chats, speaker_a, speaker_b, timestamp_str
            )
            msgs_b = self._build_messages_for_perspective(
                chats, speaker_b, speaker_a, timestamp_str
            )

            segment_ts_ms = None  # API rejects historical timestamps; rely on message content

            self._write_messages_in_batches(
                session_id=session_a.id,
                messages=msgs_a,
                segment_key=key,
                timestamp_ms=segment_ts_ms,
            )
            self._write_messages_in_batches(
                session_id=session_b.id,
                messages=msgs_b,
                segment_key=key,
                timestamp_ms=segment_ts_ms,
            )

        return {
            f"{speaker_a}_{idx}": {"session_id": session_a.id, "status": "pending"},
            f"{speaker_b}_{idx}": {"session_id": session_b.id, "status": "pending"},
        }

    def wait_for_extraction(
        self,
        session_map: dict[str, dict[str, dict[str, str]]],
        timeout: int = 300,
    ) -> dict[str, dict[str, dict[str, str]]]:
        """Poll list_memories for each session until memory counts stabilize.

        Args:
            session_map: The session map with pending statuses.
            timeout: Maximum seconds to wait for extraction.

        Returns:
            Updated session_map with status set to 'complete' or 'partial'.
        """
        all_sessions = self._collect_session_ids(session_map)
        prev_counts: dict[str, int] = {sid: -1 for sid in all_sessions}
        stable_counts: dict[str, int] = {sid: 0 for sid in all_sessions}

        logger.info("Waiting for memory extraction on %d sessions (timeout=%ds)", len(all_sessions), timeout)

        start = time.time()
        while time.time() - start < timeout:
            all_done = True

            for _conv_idx, speakers in session_map.items():
                for _speaker_key, info in speakers.items():
                    sid = info["session_id"]
                    if info["status"] == "complete":
                        continue

                    try:
                        resp = self._list_memories_with_retry(sid)
                        count = resp.total
                    except Exception:
                        logger.exception("Failed to list memories for session %s", sid)
                        all_done = False
                        continue

                    if count > 0 and count == prev_counts[sid]:
                        stable_counts[sid] += 1
                        if stable_counts[sid] >= 2:
                            info["status"] = "complete"
                            logger.info("Session %s extraction complete (%d memories)", sid, count)
                            continue
                    else:
                        stable_counts[sid] = 0

                    prev_counts[sid] = count
                    all_done = False

            if all_done:
                break
            time.sleep(10)

        for _conv_idx, speakers in session_map.items():
            for _speaker_key, info in speakers.items():
                if info["status"] != "complete":
                    info["status"] = "partial"
                    logger.warning("Session %s extraction timed out", info["session_id"])

        return session_map

    # ==================== Private helpers ====================

    def _build_messages_for_perspective(
        self,
        chats: list[dict[str, str]],
        user_speaker: str,
        assistant_speaker: str,
        timestamp_str: str,
    ) -> list[TextMessage]:
        """Build TextMessage list from a speaker's perspective.

        Args:
            chats: List of chat dicts with 'speaker' and 'text' keys.
            user_speaker: The speaker who is the 'user' in this perspective.
            assistant_speaker: The speaker who is the 'assistant' in this perspective.
            timestamp_str: Date string to prepend to each message.

        Returns:
            List of TextMessage objects for this perspective.
        """
        messages: list[TextMessage] = []
        for chat in chats:
            content = f"[{timestamp_str}] {chat['text']}"
            if chat["speaker"] == user_speaker:
                messages.append(TextMessage(role="user", content=content))
            elif chat["speaker"] == assistant_speaker:
                messages.append(TextMessage(role="assistant", content=content))
        return messages

    def _write_messages_in_batches(
        self,
        session_id: str,
        messages: list[TextMessage],
        segment_key: str,
        timestamp_ms: int | None,
    ) -> None:
        """Write messages to a session in batches of BATCH_SIZE.

        Args:
            session_id: Target session ID.
            messages: Full list of TextMessage objects to write.
            segment_key: Segment identifier (e.g. 'segment_0') for idempotency keys.
            timestamp_ms: Timestamp in milliseconds for the segment.
        """
        if not messages:
            return

        for batch_idx in range(0, len(messages), BATCH_SIZE):
            batch = messages[batch_idx:batch_idx + BATCH_SIZE]
            idempotency_key = f"{session_id}:{segment_key}:{batch_idx}"
            self._add_messages_with_retry(
                session_id=session_id,
                messages=batch,
                timestamp_ms=timestamp_ms,
                idempotency_key=idempotency_key,
            )

    @staticmethod
    def _parse_timestamp_ms(timestamp_str: str) -> int | None:
        """Parse a LOCOMO date string into epoch milliseconds.

        Handles formats like '1:56 pm on 8 May, 2023' and '2023-05-07'.

        Args:
            timestamp_str: Date/time string from the LOCOMO dataset.

        Returns:
            Milliseconds since epoch, or None if parsing fails.
        """
        if not timestamp_str:
            return None

        formats = [
            "%I:%M %p on %d %B, %Y",   # "1:56 pm on 8 May, 2023"
            "%I:%M %p on %d %B %Y",    # "1:56 pm on 8 May 2023"
            "%Y-%m-%d",                 # "2023-05-07"
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(timestamp_str, fmt)
                return int(dt.timestamp() * 1000)
            except ValueError:
                continue

        logger.warning("Failed to parse timestamp: %s", timestamp_str)
        return None

    @staticmethod
    def _collect_session_ids(
        session_map: dict[str, dict[str, dict[str, str]]],
    ) -> list[str]:
        """Extract all unique session IDs from the session map."""
        session_ids: list[str] = []
        for speakers in session_map.values():
            for info in speakers.values():
                session_ids.append(info["session_id"])
        return session_ids

    @staticmethod
    def _save_session_map(session_map: dict[str, dict[str, dict[str, str]]]) -> None:
        """Persist session map to JSON file."""
        path = Path(SESSION_MAP_FILE)
        path.write_text(json.dumps(session_map, indent=2, ensure_ascii=False), encoding="utf-8")

    # ==================== Retry-wrapped SDK calls ====================

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _create_session_with_retry(
        self,
        actor_id: str,
        assistant_id: str,
    ) -> Any:
        """Create a memory session with retry logic."""
        return self.client.create_memory_session(
            self.space_id,
            actor_id=actor_id,
            assistant_id=assistant_id,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _add_messages_with_retry(
        self,
        session_id: str,
        messages: list[TextMessage],
        timestamp_ms: int | None,
        idempotency_key: str,
    ) -> Any:
        """Add messages to a session with retry logic."""
        return self.client.add_messages(
            self.space_id,
            session_id,
            messages,
            timestamp=timestamp_ms,
            idempotency_key=idempotency_key,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    def _list_memories_with_retry(self, session_id: str) -> MemoryListResponse:
        """List memories for a session with retry logic."""
        return self.client.list_memories(
            self.space_id,
            filters=MemoryListFilter(session_id=session_id),
        )
