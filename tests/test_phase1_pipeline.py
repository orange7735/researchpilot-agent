import asyncio
from dataclasses import dataclass
import json
import time
from typing import Any
from src.agents.planner import PlannerAgent
from src.agents.researcher import ResearcherAgent
from src.pipeline import ResearchPilotPipeline


@dataclass
class FakeMessage:
    content: str


@dataclass
class FakeChoice:
    message: FakeMessage


@dataclass
class FakeUsage:
    total_tokens: int


@dataclass
class FakeCompletion:
    choices: list[FakeChoice]
    usage: FakeUsage | None = None


class FakeAsyncCompletions:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.delay_sec = delay_sec
        self.in_flight = 0
        self.max_in_flight = 0

    async def create(self, **kwargs: Any) -> FakeCompletion:
        messages = kwargs.get("messages", [])
        sys_prompt = messages[0]["content"] if messages else ""
        user_prompt = messages[-1]["content"] if messages else ""

        if "调研规划师" in sys_prompt:
            payload = {
                "topic": "RAG 框架对比",
                "objective": "对比检索准确率与部署成本",
                "sub_questions": [
                    {"id": "Q1", "question": "检索准确率对比", "search_query": "RAG accuracy", "focus": "Recall"},
                    {"id": "Q2", "question": "部署运维成本", "search_query": "RAG deploy cost", "focus": "Cost"},
                    {"id": "Q3", "question": "生态与扩展性", "search_query": "RAG ecosystem", "focus": "Ecosystem"},
                    {"id": "Q4", "question": "局限与风险", "search_query": "RAG limitations", "focus": "Risks"},
                ],
            }
            return FakeCompletion(
                choices=[FakeChoice(message=FakeMessage(content=f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"))],
                usage=FakeUsage(total_tokens=100),
            )

        if "技术研报主笔" in sys_prompt:
            return FakeCompletion(
                choices=[FakeChoice(message=FakeMessage(content=f"# 调研报告\n\n{user_prompt[:80]}"))],
                usage=FakeUsage(total_tokens=200),
            )

        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay_sec > 0:
                await asyncio.sleep(self.delay_sec)
        finally:
            self.in_flight -= 1

        return FakeCompletion(
            choices=[FakeChoice(message=FakeMessage(content="- 要点一：实测有效\n- 要点二：适合中小规模"))],
            usage=FakeUsage(total_tokens=50),
        )


class FakeAsyncChat:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.completions = FakeAsyncCompletions(delay_sec=delay_sec)


class FakeAsyncClient:
    def __init__(self, delay_sec: float = 0.0) -> None:
        self.chat = FakeAsyncChat(delay_sec=delay_sec)


def test_planner_parses_fenced_json() -> None:
    client = FakeAsyncClient()
    planner = PlannerAgent(client)
    plan, tokens = asyncio.run(planner.plan("RAG 框架对比"))
    assert len(plan.sub_questions) == 4
    assert plan.sub_questions[0].id == "Q1"
    assert tokens == 100


def test_researcher_concurrency_and_semaphore_cap() -> None:
    client_fast = FakeAsyncClient(delay_sec=0.12)
    planner = PlannerAgent(client_fast)
    plan, _ = asyncio.run(planner.plan("RAG 框架对比"))

    researcher_parallel = ResearcherAgent(client_fast, max_concurrency=4, enable_web_search=False)
    t0 = time.perf_counter()
    findings = asyncio.run(researcher_parallel.research_all(plan.sub_questions))
    wall = time.perf_counter() - t0

    assert len(findings) == 4
    assert wall < 0.30  # 4 x 0.12s sequential would be >= 0.48s
    assert client_fast.chat.completions.max_in_flight == 4

    client_capped = FakeAsyncClient(delay_sec=0.08)
    researcher_capped = ResearcherAgent(client_capped, max_concurrency=2, enable_web_search=False)
    asyncio.run(researcher_capped.research_all(plan.sub_questions))
    assert client_capped.chat.completions.max_in_flight <= 2


def test_pipeline_end_to_end_and_timing() -> None:
    client = FakeAsyncClient(delay_sec=0.08)
    pipeline = ResearchPilotPipeline(client=client, max_concurrency=4, enable_web_search=False, enable_critic=False)
    result = asyncio.run(pipeline.run("RAG 框架对比"))

    assert len(result.findings) == 4
    assert result.total_tokens == 100 + 4 * 50 + 200
    assert result.research_sum_ms >= result.research_wall_ms
    assert "# 调研报告" in result.report_markdown
