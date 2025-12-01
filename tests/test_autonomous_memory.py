import json
from unittest.mock import MagicMock

import pytest

from mem0.autonomous import AutonomousMemory, AutonomousMemoryConfig


class DummyLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_response(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if not self.responses:
            return ""
        return self.responses.pop(0)


@pytest.mark.asyncio
async def test_autonomous_memory_adds_high_value_memories():
    score_response = "0.82"
    extraction_response = json.dumps(
        [
            {
                "category": "preference",
                "content": "User prefers dark mode for comfort",
                "confidence": 0.88,
                "evidence": "I love dark mode",
            }
        ]
    )

    llm = DummyLLM([score_response, extraction_response])
    memory = MagicMock()
    memory.search.return_value = {"results": []}

    handler = AutonomousMemory(memory, llm, config=AutonomousMemoryConfig(importance_threshold=0.6))

    await handler.on_message("I love dark mode", user_id="user-1")
    await handler.wait_for_pending()

    memory.search.assert_called_once()
    memory.add.assert_called_once()

    add_call = memory.add.call_args
    messages_arg = add_call[0][0]
    metadata_kwarg = add_call.kwargs.get("metadata")

    assert messages_arg[0]["content"] == "User prefers dark mode for comfort"
    assert metadata_kwarg["category"] == "preference"
    assert metadata_kwarg["confidence"] == 0.88
    assert metadata_kwarg["evidence"] == "I love dark mode"


@pytest.mark.asyncio
async def test_autonomous_memory_skips_duplicates():
    llm = DummyLLM(["0.91", json.dumps([{ "content": "User prefers dark mode"}])])
    memory = MagicMock()
    memory.search.return_value = {"results": [{"score": 0.95, "memory": "User prefers dark mode"}]}

    handler = AutonomousMemory(memory, llm, config=AutonomousMemoryConfig(importance_threshold=0.7))

    await handler.on_message("I love dark mode", user_id="user-1")
    await handler.wait_for_pending()

    memory.search.assert_called_once()
    memory.add.assert_not_called()


@pytest.mark.asyncio
async def test_autonomous_memory_respects_threshold():
    llm = DummyLLM(["0.21"])
    memory = MagicMock()

    handler = AutonomousMemory(memory, llm, config=AutonomousMemoryConfig(importance_threshold=0.5))

    await handler.on_message("I love dark mode", user_id="user-1")
    await handler.wait_for_pending()

    assert len(llm.calls) == 1  # only scoring happened
    memory.search.assert_not_called()
    memory.add.assert_not_called()
