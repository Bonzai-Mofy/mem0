import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional

from mem0.exceptions import ValidationError as Mem0ValidationError
from mem0.memory.utils import extract_json

from .config import AutonomousMemoryConfig

logger = logging.getLogger(__name__)


class AutonomousMemory:
    """Automatically score, extract, deduplicate, and write memories.

    The class is intentionally lightweight: feed it messages via ``on_message`` and it
    will score memorability, extract structured facts when the score crosses the
    configured threshold, deduplicate against existing memories, and write to Mem0.
    """

    def __init__(
        self,
        memory_client,
        llm,
        *,
        config: Optional[AutonomousMemoryConfig] = None,
    ):
        self.memory = memory_client
        self.llm = llm
        self.config = config or AutonomousMemoryConfig()
        self.buffer: List[Dict[str, Any]] = []
        self._pending_tasks: set[asyncio.Task] = set()

    async def on_message(
        self,
        message: str,
        *,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        role: str = "user",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Handle a new message from the conversation stream.

        A background task is spawned for user messages so the main interaction loop
        stays fast. Supply at least one of ``user_id``/``agent_id``/``run_id`` so
        deduplication and writes are correctly scoped.
        """

        if not any([user_id, agent_id, run_id]):
            raise Mem0ValidationError(
                message="At least one of 'user_id', 'agent_id', or 'run_id' must be provided.",
                error_code="VALIDATION_001",
                details={"user_id": user_id, "agent_id": agent_id, "run_id": run_id},
                suggestion="Pass a session identifier to scope autonomous memory writes.",
            )

        self.buffer.append({"role": role, "content": message, "metadata": metadata or {}})
        if len(self.buffer) > self.config.buffer_size:
            self.buffer.pop(0)

        if role != "user":
            return

        task = asyncio.create_task(
            self._process_message(
                message,
                user_id=user_id,
                agent_id=agent_id,
                run_id=run_id,
                metadata=metadata,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    async def wait_for_pending(self) -> None:
        """Wait for all background processing tasks to finish (useful in tests)."""

        if not self._pending_tasks:
            return

        await asyncio.gather(*list(self._pending_tasks))

    async def _process_message(
        self,
        message: str,
        *,
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        score = await self._score_importance(message)
        if score < self.config.importance_threshold:
            return

        context = self._get_context_window()
        extracted_items = await self._extract_memories(context)

        for item in extracted_items:
            normalized_content = item.get("content", "").strip()
            if not normalized_content:
                continue

            if await self._is_duplicate(
                normalized_content,
                user_id=user_id,
                agent_id=agent_id,
                run_id=run_id,
            ):
                continue

            memory_metadata = self._build_metadata(item, base_metadata=metadata)
            await asyncio.to_thread(
                self.memory.add,
                [{"role": "assistant", "content": normalized_content}],
                user_id=user_id,
                agent_id=agent_id,
                run_id=run_id,
                metadata=memory_metadata if memory_metadata else None,
                infer=False,
            )

    def _get_context_window(self) -> List[Dict[str, Any]]:
        return self.buffer[-self.config.context_window :]

    async def _score_importance(self, message: str) -> float:
        prompt = self.config.importance_prompt.format(message=message)

        raw_response = await asyncio.to_thread(
            self.llm.generate_response,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=16,
        )
        text_response = self._response_to_text(raw_response)

        score_match = re.search(r"([0-1](?:\.\d+)?)", text_response)
        if not score_match:
            logger.debug("Importance scorer returned unparseable response: %s", text_response)
            return 0.0

        try:
            parsed = float(score_match.group(1))
        except ValueError:
            return 0.0

        return max(0.0, min(1.0, parsed))

    async def _extract_memories(self, context_messages: List[Dict[str, Any]]):
        if not context_messages:
            return []

        formatted_context = "\n".join(
            f"{message['role']}: {message['content']}" for message in context_messages
        )
        prompt = self.config.extraction_prompt.format(context=formatted_context)

        raw_response = await asyncio.to_thread(
            self.llm.generate_response,
            messages=[{"role": "user", "content": prompt}],
        )

        text_response = self._response_to_text(raw_response)

        try:
            normalized_json = extract_json(text_response)
            data = json.loads(normalized_json)
        except Exception:
            logger.debug("Extractor returned non-JSON response: %s", text_response)
            return []

        if isinstance(data, dict):
            data = [data]

        return [item for item in data if isinstance(item, dict)]

    async def _is_duplicate(
        self,
        content: str,
        *,
        user_id: Optional[str],
        agent_id: Optional[str],
        run_id: Optional[str],
    ) -> bool:
        search_results = await asyncio.to_thread(
            self.memory.search,
            content,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            limit=self.config.deduplication_limit,
            threshold=self.config.duplicate_score_threshold,
            rerank=False,
        )

        results = search_results.get("results") if isinstance(search_results, dict) else search_results
        if not results:
            return False

        for result in results:
            if result.get("score", 0) >= self.config.duplicate_score_threshold:
                return True

        return False

    def _build_metadata(
        self, item: Dict[str, Any], *, base_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {}
        metadata.update(base_metadata or {})

        for key in ("category", "confidence", "evidence"):
            value = item.get(key)
            if value is not None:
                metadata[key] = value

        item_metadata = item.get("metadata")
        if isinstance(item_metadata, dict):
            metadata.update(item_metadata)

        return metadata

    def _response_to_text(self, response: Any) -> str:
        if isinstance(response, str):
            return response

        if isinstance(response, dict):
            if "content" in response and isinstance(response["content"], str):
                return response["content"]
            if "content" in response and isinstance(response["content"], list):
                # Some providers return list of content blocks
                return "".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in response["content"])

        return str(response)
