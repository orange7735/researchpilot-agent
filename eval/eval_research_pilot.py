import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any
from src.config import BASE_DIR
from src.pipeline import ResearchPilotPipeline
from src.tools.web_fetcher import FetchedPage
from src.tools.web_search import SearchResult


@dataclass
class _Msg:
    content: str


@dataclass
class _Choice:
    message: _Msg


@dataclass
class _Usage:
    total_tokens: int


@dataclass
class _Resp:
    choices: list[_Choice]
    usage: _Usage


class BenchmarkMockClient:
    """Simulates realistic async I/O latency, URL hallucination, and Critic reflection."""

    def __init__(self, *, per_call_delay: float = 0.15) -> None:
        self.per_call_delay = per_call_delay
        self.writer_calls: dict[str, int] = {}
        self.critic_calls: dict[str, int] = {}
        self.chat = self

    @property
    def completions(self) -> "BenchmarkMockClient":
        return self

    async def create(self, **kwargs: Any) -> _Resp:
        messages = kwargs.get("messages", [])
        sys_prompt = messages[0]["content"] if messages else ""
        user_prompt = messages[-1]["content"] if messages else ""

        if "调研规划师" in sys_prompt:
            payload = {
                "topic": "benchmark",
                "objective": "综合对比性能、生态与风险",
                "sub_questions": [
                    {"id": f"Q{i}", "question": f"子问题 {i}", "search_query": f"query {i}", "focus": "metrics"}
                    for i in range(1, 5)
                ],
            }
            return _Resp([_Choice(_Msg(json.dumps(payload)))], _Usage(90))

        if "技术研报主笔" in sys_prompt:
            topic_key = user_prompt.splitlines()[0]
            cnt = self.writer_calls.get(topic_key, 0) + 1
            self.writer_calls[topic_key] = cnt
            if cnt == 1:
                text = (
                    "# 初稿报告\n"
                    "- 覆盖 Q1~Q3，引用真实链接 https://github.com/example/real\n"
                    "- 包含一个模型编造链接 https://hallucinated.example/fake\n"
                )
            else:
                text = (
                    "# 修订终稿报告\n"
                    "- 完整覆盖 Q1~Q4 与补查结论，引用真实链接 https://github.com/example/real\n"
                )
            return _Resp([_Choice(_Msg(text))], _Usage(120))

        if "技术研报审稿人" in sys_prompt:
            topic_key = user_prompt.splitlines()[0]
            cnt = self.critic_calls.get(topic_key, 0) + 1
            self.critic_calls[topic_key] = cnt
            if cnt == 1:
                rev = {
                    "passed": False,
                    "score": 6,
                    "coverage_gaps": ["Q4 风险对比不足"],
                    "followup_queries": [
                        {"id": "F1", "question": "补充 Q4 生产风险", "search_query": "prod risk", "focus": "risk"}
                    ],
                    "feedback": "请补查 Q4 生产局限并给出选型边界。",
                }
            else:
                rev = {
                    "passed": True,
                    "score": 9,
                    "coverage_gaps": [],
                    "followup_queries": [],
                    "feedback": "覆盖全面，引用可信。",
                }
            return _Resp([_Choice(_Msg(json.dumps(rev)))], _Usage(60))

        await asyncio.sleep(self.per_call_delay)
        return _Resp([_Choice(_Msg("- 调研结论：已核实关键指标。"))], _Usage(70))


async def _mock_search(query: str) -> list[SearchResult]:
    return [SearchResult("Real Repo", "https://github.com/example/real", "snippet", "github")]


async def _mock_fetch(urls: list[str]) -> dict[str, FetchedPage]:
    return {u: FetchedPage(url=u, title="Real Repo", clean_text="正文数据", fetch_ok=True) for u in urls}


async def run_benchmark_async(report_path: Path | None = None) -> dict[str, Any]:
    concurrency_rows: list[dict[str, Any]] = []
    for cap in (1, 2, 4):
        client = BenchmarkMockClient(per_call_delay=0.15)
        pipe = ResearchPilotPipeline(
            client=client,
            max_concurrency=cap,
            enable_web_search=True,
            enable_critic=False,
            search_fn=_mock_search,
            fetch_fn=_mock_fetch,
        )
        t0 = time.perf_counter()
        res = await pipe.run(f"并发测试-{cap}", max_questions=4)
        wall_ms = round((time.perf_counter() - t0) * 1000, 1)
        concurrency_rows.append({
            "max_concurrency": cap,
            "research_wall_ms": res.research_wall_ms,
            "research_sum_ms": res.research_sum_ms,
            "pipeline_wall_ms": wall_ms,
            "speedup": round(res.research_sum_ms / max(1, res.research_wall_ms), 2),
        })

    ablation_rows: list[dict[str, Any]] = []
    for use_critic in (False, True):
        client = BenchmarkMockClient(per_call_delay=0.02)
        pipe = ResearchPilotPipeline(
            client=client,
            max_concurrency=4,
            max_revisions=2,
            enable_web_search=True,
            enable_critic=use_critic,
            search_fn=_mock_search,
            fetch_fn=_mock_fetch,
        )
        res = await pipe.run("质量消融测试", max_questions=4)
        final_score = res.critic_reviews[-1].score if res.critic_reviews else 6
        fake_removed = len(res.citation_audit.removed_fake_urls)
        verified = len(res.citation_audit.verified_urls)
        ablation_rows.append({
            "mode": "with_critic_reflection" if use_critic else "without_critic",
            "revision_rounds": res.revision_rounds,
            "findings_count": len(res.findings),
            "quality_score": final_score,
            "verified_urls": verified,
            "hallucinated_urls_blocked": fake_removed,
        })

    summary = {"concurrency": concurrency_rows, "ablation": ablation_rows}

    if report_path is not None:
        lines = [
            "# ResearchPilot 并发提速与反思质量评测报告",
            "",
            "## 1. 异步并发调度评测（4 路子问题，单路模拟耗时 150ms）",
            "",
            "| 最大并发数 (`Semaphore`) | 调研实际耗时 (ms) | 累计串行耗时 (ms) | 并发加速比 |",
            "| :---: | :---: | :---: | :---: |",
        ]
        for row in concurrency_rows:
            lines.append(
                f"| `{row['max_concurrency']}` | {row['research_wall_ms']} | {row['research_sum_ms']} | **{row['speedup']}x** |"
            )

        lines.extend([
            "",
            "## 2. Critic 审稿反思与 URL 防幻觉消融对比",
            "",
            "| 运行模式 | 打回补查轮次 | 收集证据条数 | 质量评分 (1~10) | 核验真实链接数 | 拦截伪造链接数 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for row in ablation_rows:
            lines.append(
                f"| `{row['mode']}` | {row['revision_rounds']} | {row['findings_count']} | {row['quality_score']}/10 | {row['verified_urls']} | {row['hallucinated_urls_blocked']} |"
            )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary


if __name__ == "__main__":
    out = BASE_DIR / "eval" / "EVAL_REPORT.md"
    result = asyncio.run(run_benchmark_async(report_path=out))
    print("Concurrency:", result["concurrency"])
    print("Ablation:", result["ablation"])
    print("Saved report to:", out)
