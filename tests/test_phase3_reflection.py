import asyncio
import json
from pathlib import Path
from typing import Any
from src.pipeline import ResearchPilotPipeline
from src.tools.pdf_exporter import export_markdown_to_pdf
from src.tools.web_fetcher import FetchedPage
from src.tools.web_search import SearchResult
from tests.test_phase1_pipeline import FakeChoice, FakeCompletion, FakeMessage, FakeUsage


class _ReflectionCompletions:
    def __init__(self, *, always_reject: bool = False) -> None:
        self.always_reject = always_reject
        self.critic_calls = 0
        self.writer_calls = 0

    async def create(self, **kwargs: Any) -> FakeCompletion:
        messages = kwargs.get("messages", [])
        sys_prompt = messages[0]["content"] if messages else ""

        if "调研规划师" in sys_prompt:
            payload = {
                "topic": "RAG 框架对比",
                "objective": "对比检索与部署",
                "sub_questions": [
                    {"id": "Q1", "question": "检索准确率", "search_query": "rag recall", "focus": "Recall"}
                ],
            }
            return FakeCompletion([FakeChoice(FakeMessage(json.dumps(payload)))], FakeUsage(50))

        if "技术研报主笔" in sys_prompt:
            self.writer_calls += 1
            if self.writer_calls == 1:
                return FakeCompletion([FakeChoice(FakeMessage("# 初稿\n缺少性能对比数字。"))], FakeUsage(70))
            return FakeCompletion(
                [FakeChoice(FakeMessage("# 修订终稿\n补充了吞吐与延迟实测数据，引用 https://github.com/qdrant/qdrant"))],
                FakeUsage(90),
            )

        if "技术研报审稿人" in sys_prompt:
            self.critic_calls += 1
            if self.always_reject or self.critic_calls == 1:
                review = {
                    "passed": False,
                    "score": 5,
                    "coverage_gaps": ["缺少延迟与吞吐对比"],
                    "followup_queries": [
                        {"id": "F1", "question": "补充 Qdrant 性能延迟数据", "search_query": "qdrant latency", "focus": "P99"}
                    ],
                    "feedback": "请补充具体性能与选型对比。",
                }
                return FakeCompletion([FakeChoice(FakeMessage(json.dumps(review)))], FakeUsage(40))
            review = {
                "passed": True,
                "score": 9,
                "coverage_gaps": [],
                "followup_queries": [],
                "feedback": "论据完整，可交付。",
            }
            return FakeCompletion([FakeChoice(FakeMessage(json.dumps(review)))], FakeUsage(40))

        return FakeCompletion([FakeChoice(FakeMessage("- 调研要点：P99 延迟低至 12ms"))], FakeUsage(30))


class _FakeReflectionClient:
    def __init__(self, *, always_reject: bool = False) -> None:
        self.chat = type("Chat", (), {"completions": _ReflectionCompletions(always_reject=always_reject)})()


def test_critic_reflection_triggers_followup_and_improves_score() -> None:
    async def mock_search(query: str) -> list[SearchResult]:
        return [SearchResult("Qdrant Repo", "https://github.com/qdrant/qdrant", "fast vector db", "github")]

    async def mock_fetch(urls: list[str]) -> dict[str, FetchedPage]:
        return {u: FetchedPage(url=u, title="Qdrant", clean_text="Qdrant supports fast HNSW filtering.", fetch_ok=True) for u in urls}

    pipeline = ResearchPilotPipeline(
        client=_FakeReflectionClient(always_reject=False),
        max_revisions=2,
        enable_web_search=True,
        enable_critic=True,
        search_fn=mock_search,
        fetch_fn=mock_fetch,
    )
    res = asyncio.run(pipeline.run("RAG 框架对比"))

    assert res.revision_rounds == 1
    assert len(res.critic_reviews) == 2
    assert res.critic_reviews[0].score == 5
    assert res.critic_reviews[1].score == 9
    assert res.critic_reviews[1].passed is True
    assert len(res.findings) == 2  # Q1 + F1 follow-up
    assert "修订终稿" in res.report_markdown


def test_critic_max_revisions_prevents_infinite_loop() -> None:
    pipeline = ResearchPilotPipeline(
        client=_FakeReflectionClient(always_reject=True),
        max_revisions=2,
        enable_web_search=False,
        enable_critic=True,
    )
    res = asyncio.run(pipeline.run("RAG 框架对比"))
    assert res.revision_rounds == 2
    assert len(res.critic_reviews) == 3  # Initial + 2 revisions


def test_export_markdown_to_pdf(tmp_path: Path) -> None:
    sample_md = """# 测试调研报告

## 一、对比结论

| 框架 | 特点 | 适用场景 |
| :--- | :--- | :--- |
| `LangGraph` | 状态图可控 | 复杂审批与反思流 |
| `CrewAI` | 角色编排 | 线性团队协作 |

- 引用来源：[LangGraph](https://github.com/langchain-ai/langgraph)
"""
    out_pdf = export_markdown_to_pdf(sample_md, tmp_path / "test_report.pdf", title="测试报告")
    if out_pdf is not None:
        assert out_pdf.exists()
        assert out_pdf.read_bytes().startswith(b"%PDF-")


def test_critic_repairs_bad_json_and_gracefully_degrades() -> None:
    from src.agents.critic import CriticAgent
    from src.agents.planner import ResearchPlan, SubQuestion

    class _RepairCompletions:
        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)

        async def create(self, **kwargs: Any) -> FakeCompletion:
            return FakeCompletion([FakeChoice(FakeMessage(self._responses.pop(0)))], FakeUsage(25))

    plan = ResearchPlan(
        topic="MCP",
        objective="研究 MCP",
        sub_questions=[SubQuestion(id="Q1", question="协议架构", search_query="mcp", focus="arch")],
    )

    # 1. First response has unescaped quote error, retry succeeds
    repair_client = type("C", (), {"chat": type("Ch", (), {"completions": _RepairCompletions([
        '{"passed": true, "score": 8, "feedback": "包含"未转义引号"导致出错"}',
        '{"passed": true, "score": 8, "coverage_gaps": [], "followup_queries": [], "feedback": "修复成功"}',
    ])})()})()
    review, tokens = asyncio.run(CriticAgent(repair_client).review(plan, "# 报告"))
    assert review.passed is True
    assert review.score == 8
    assert tokens == 50

    # 2. All retries fail -> graceful fallback instead of raising
    broken_client = type("C", (), {"chat": type("Ch", (), {"completions": _RepairCompletions([
        "{broken", "{still broken", "{again broken"
    ])})()})()
    fallback_review, _ = asyncio.run(CriticAgent(broken_client).review(plan, "# 报告"))
    assert fallback_review.passed is True
    assert fallback_review.score == 7
    assert "降级放行" in fallback_review.feedback
