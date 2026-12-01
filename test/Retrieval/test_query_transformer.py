import asyncio
import pytest

from src.Retreival.query_transformation import QueryTransformer, TransformationType


# ---------------------------------------------------------------------------
# Input & Initialization Validation
# ---------------------------------------------------------------------------

def test_init_validation():
    with pytest.raises(TypeError):
        QueryTransformer(llm_fn="not_a_callable")  # type: ignore[arg-type]

    async def dummy(s: str, u: str) -> str:
        return "ok"

    with pytest.raises(ValueError):
        QueryTransformer(llm_fn=dummy, timeout_seconds=0)
    with pytest.raises(ValueError):
        QueryTransformer(llm_fn=dummy, max_retries=-1)
    with pytest.raises(ValueError):
        QueryTransformer(llm_fn=dummy, default_num_queries=0)


@pytest.mark.asyncio
async def test_transform_input_validation():
    async def dummy(s: str, u: str) -> str:
        return "ok"

    qt = QueryTransformer(llm_fn=dummy)

    with pytest.raises(ValueError):
        await qt.transform("   ", "rewrite")
    with pytest.raises(ValueError):
        await qt.transform("", "rewrite")
    with pytest.raises(ValueError):
        await qt.transform("valid query", "unknown_strategy")
    with pytest.raises(ValueError):
        await qt.transform("valid query", "multi_query", num_queries=0)


# ---------------------------------------------------------------------------
# Happy Paths (Rewrite, Multi-Query, HyDE)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rewrite_happy_path():
    async def llm(system_prompt: str, user_prompt: str) -> str:
        return '"What are the eligibility criteria for PM-JAY?"'

    qt = QueryTransformer(llm_fn=llm)
    result = await qt.transform(
        "What about its eligibility?",
        TransformationType.REWRITE,
        conversation_history=[{"role": "user", "content": "Tell me about PM-JAY."}],
    )

    assert result.used_fallback is False
    assert result.error is None
    assert result.strategy == TransformationType.REWRITE
    assert result.transformed_queries == ["What are the eligibility criteria for PM-JAY?"]
    assert result.latency_ms >= 0


@pytest.mark.asyncio
async def test_hyde_happy_path():
    passage = "PM-JAY provides health coverage up to 5 lakh rupees per family per year."

    async def llm(system_prompt: str, user_prompt: str) -> str:
        return passage

    qt = QueryTransformer(llm_fn=llm)
    result = await qt.transform("What is PM-JAY coverage?", "hyde")

    assert result.used_fallback is False
    assert result.strategy == TransformationType.HYDE
    assert result.transformed_queries == [passage]


@pytest.mark.asyncio
async def test_multi_query_json_and_deduplication():
    async def llm(system_prompt: str, user_prompt: str) -> str:
        return '["pm-jay eligibility", "PM-JAY Eligibility", "who qualifies for pm-jay", "income limit for pm-jay"]'

    qt = QueryTransformer(llm_fn=llm)
    result = await qt.transform(
        "PM-JAY eligibility",
        "multi_query",
        num_queries=2,
        include_original_in_multi=True,
    )

    assert result.used_fallback is False
    # Original + up to 2 unique generated queries
    assert result.transformed_queries == [
        "PM-JAY eligibility",
        "who qualifies for pm-jay",
        "income limit for pm-jay",
    ]


# ---------------------------------------------------------------------------
# Malformed Outputs & Fallback Behavior
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_multi_query_markdown_fenced_json():
    async def llm(system_prompt: str, user_prompt: str) -> str:
        return '```json\n["query one", "query two"]\n```'

    qt = QueryTransformer(llm_fn=llm)
    result = await qt.transform("base", "multi_query", include_original_in_multi=False)

    assert result.used_fallback is False
    assert result.transformed_queries == ["query one", "query two"]


@pytest.mark.asyncio
async def test_multi_query_numbered_list_fallback_parser():
    async def llm(system_prompt: str, user_prompt: str) -> str:
        return (
            "Here are 3 search queries:\n"
            "1. first expanded query\n"
            "2. second expanded query\n"
            "- third expanded query\n"
        )

    qt = QueryTransformer(llm_fn=llm)
    result = await qt.transform("base", "multi_query", include_original_in_multi=False)

    assert result.used_fallback is False
    assert result.transformed_queries == [
        "first expanded query",
        "second expanded query",
        "third expanded query",
    ]


@pytest.mark.asyncio
async def test_empty_llm_output_triggers_fallback():
    async def llm(system_prompt: str, user_prompt: str) -> str:
        return "   "

    qt = QueryTransformer(llm_fn=llm, max_retries=0)
    result = await qt.transform("original query", "rewrite")

    assert result.used_fallback is True
    assert result.transformed_queries == ["original query"]
    assert result.error is not None
    assert "ValueError" in result.error or "RuntimeError" in result.error


# ---------------------------------------------------------------------------
# Retries & Timeouts
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retries_succeed_after_transient_error():
    attempts = 0

    async def flaky_llm(system_prompt: str, user_prompt: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("Temporary network glitch")
        return "recovered rewritten query"

    qt = QueryTransformer(llm_fn=flaky_llm, max_retries=2, retry_base_delay=0.01)
    result = await qt.transform("original", "rewrite")

    assert attempts == 3
    assert result.used_fallback is False
    assert result.transformed_queries == ["recovered rewritten query"]


@pytest.mark.asyncio
async def test_retries_exhausted_falls_back():
    attempts = 0

    async def broken_llm(system_prompt: str, user_prompt: str) -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("API 503")

    qt = QueryTransformer(llm_fn=broken_llm, max_retries=2, retry_base_delay=0.01)
    result = await qt.transform("original", "hyde")

    assert attempts == 3
    assert result.used_fallback is True
    assert result.transformed_queries == ["original"]
    assert "API 503" in (result.error or "")


@pytest.mark.asyncio
async def test_timeout_triggers_fallback():
    async def slow_llm(system_prompt: str, user_prompt: str) -> str:
        await asyncio.sleep(0.5)
        return "too late"

    qt = QueryTransformer(
        llm_fn=slow_llm,
        timeout_seconds=0.05,
        max_retries=1,
        retry_base_delay=0.01,
    )
    result = await qt.transform("original", "rewrite")

    assert result.used_fallback is True
    assert result.transformed_queries == ["original"]
    assert result.error is not None


# ---------------------------------------------------------------------------
# Sync Callable Compatibility
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_sync_callable_runs_without_error():
    def sync_llm(system_prompt: str, user_prompt: str) -> str:
        return "sync rewritten query"

    qt = QueryTransformer(llm_fn=sync_llm)
    result = await qt.transform("original", "rewrite")

    assert result.used_fallback is False
    assert result.transformed_queries == ["sync rewritten query"]


# ---------------------------------------------------------------------------
# Prompt Structure, XML Tag Isolation & History Truncation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_prompt_structure_and_history_bounds():
    captured: dict[str, str] = {}

    async def spy_llm(system_prompt: str, user_prompt: str) -> str:
        captured["system"] = system_prompt
        captured["user"] = user_prompt
        return "rewritten"

    qt = QueryTransformer(
        llm_fn=spy_llm,
        max_query_chars=20,
        max_history_turns=2,
        max_message_chars=10,
    )

    history = [
        {"role": "user", "content": "turn 1 should be dropped"},
        {"role": "assistant", "content": "turn 2 kept and truncated"},
        {"role": "user", "content": "turn 3 kept and truncated"},
    ]

    await qt.transform("a" * 50, "rewrite", conversation_history=history)

    assert "<conversation_history>" in captured["user"]
    assert "<user_query>" in captured["user"]
    assert "turn 1" not in captured["user"]
    assert "assistant: turn 2 kep" in captured["user"]
    assert "user: turn 3 kep" in captured["user"]
    # Query truncated to 20 chars
    assert f"<user_query>\n{'a' * 20}\n</user_query>" in captured["user"]