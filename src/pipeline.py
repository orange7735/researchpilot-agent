from dataclasses import dataclass, field
import time
from typing import Any, Awaitable, Callable
from openai import AsyncOpenAI
from src.agents.citation_verifier import CitationAudit
from src.agents.critic import CriticAgent, CriticReview
from src.agents.planner import PlannerAgent, ResearchPlan
from src.agents.researcher import FetchFn, ResearchFinding, ResearcherAgent, SearchFn
from src.agents.writer import WriterAgent


@dataclass
class PipelineResult:
    plan: ResearchPlan
    findings: list[ResearchFinding]
    report_markdown: str
    citation_audit: CitationAudit
    critic_reviews: list[CriticReview] = field(default_factory=list)
    revision_rounds: int = 0
    total_tokens: int = 0
    total_elapsed_ms: int = 0
    research_wall_ms: int = 0
    research_sum_ms: int = 0


class ResearchPilotPipeline:
    """Phase 3 Multi-Agent pipeline: Planner -> Concurrent Researchers -> Writer <-> Critic Reflection."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        api_key: str = "",
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        tavily_api_key: str = "",
        max_concurrency: int = 3,
        max_revisions: int = 2,
        enable_web_search: bool = True,
        enable_critic: bool = True,
        search_fn: SearchFn | None = None,
        fetch_fn: FetchFn | None = None,
    ) -> None:
        self.client = client or AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.max_revisions = max(0, max_revisions)
        self.enable_critic = enable_critic
        self.planner = PlannerAgent(self.client, model=model)
        self.researcher = ResearcherAgent(
            self.client,
            model=model,
            max_concurrency=max_concurrency,
            tavily_api_key=tavily_api_key,
            enable_web_search=enable_web_search,
            search_fn=search_fn,
            fetch_fn=fetch_fn,
        )
        self.writer = WriterAgent(self.client, model=model)
        self.critic = CriticAgent(self.client, model=model)

    async def run(
        self,
        topic: str,
        *,
        max_questions: int = 4,
        on_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    ) -> PipelineResult:
        async def emit(event_name: str, data: dict[str, Any]) -> None:
            if on_event is not None:
                await on_event(event_name, data)

        t_all = time.perf_counter()
        await emit("status", {"stage": "planner", "message": f"Planner 正在拆解调研主题: {topic}"})
        plan, plan_tokens = await self.planner.plan(topic, max_questions=max_questions)
        await emit("planner_done", {
            "objective": plan.objective,
            "sub_questions": [q.model_dump() for q in plan.sub_questions],
        })

        t_res = time.perf_counter()
        await emit("status", {"stage": "researcher", "message": f"已派出 {len(plan.sub_questions)} 路 Researcher 并发联网检索..."})
        findings = await self.researcher.research_all(plan.sub_questions)
        research_wall_ms = int((time.perf_counter() - t_res) * 1000)
        await emit("researcher_done", {
            "round": 0,
            "wall_ms": research_wall_ms,
            "findings": [
                {
                    "id": f.question_id,
                    "question": f.question,
                    "sources_count": len(f.sources),
                    "elapsed_ms": f.elapsed_ms,
                }
                for f in findings
            ],
        })

        await emit("status", {"stage": "writer", "message": "Writer 正在整合笔记并核验引用链接..."})
        report, audit, writer_tokens = await self.writer.write_report(plan, findings)
        total_tokens = plan_tokens + writer_tokens
        await emit("writer_done", {
            "round": 0,
            "verified_urls": len(audit.verified_urls),
            "removed_fake_urls": len(audit.removed_fake_urls),
        })

        critic_reviews: list[CriticReview] = []
        revision_rounds = 0

        if self.enable_critic:
            for _ in range(self.max_revisions + 1):
                await emit("status", {"stage": "critic", "message": "Critic 审稿人正在核查报告覆盖度与论据..."})
                review, critic_tokens = await self.critic.review(plan, report)
                total_tokens += critic_tokens
                critic_reviews.append(review)
                await emit("critic_done", {
                    "round": revision_rounds,
                    "passed": review.passed,
                    "score": review.score,
                    "coverage_gaps": review.coverage_gaps,
                    "feedback": review.feedback,
                })

                if review.passed or revision_rounds >= self.max_revisions:
                    break

                revision_rounds += 1
                if review.followup_queries:
                    await emit("status", {"stage": "researcher", "message": f"第 {revision_rounds} 轮补查：派出 {len(review.followup_queries)} 路 Researcher..."})
                    t_follow = time.perf_counter()
                    extra_findings = await self.researcher.research_all(review.followup_queries)
                    research_wall_ms += int((time.perf_counter() - t_follow) * 1000)
                    findings.extend(extra_findings)
                    await emit("researcher_done", {
                        "round": revision_rounds,
                        "wall_ms": research_wall_ms,
                        "findings": [
                            {
                                "id": f.question_id,
                                "question": f.question,
                                "sources_count": len(f.sources),
                                "elapsed_ms": f.elapsed_ms,
                            }
                            for f in extra_findings
                        ],
                    })

                feedback_parts = []
                if review.coverage_gaps:
                    feedback_parts.append("遗漏项: " + "；".join(review.coverage_gaps))
                if review.feedback:
                    feedback_parts.append("修改建议: " + review.feedback)
                feedback_text = "\n".join(feedback_parts) or "请补充未覆盖子问题的具体依据。"

                await emit("status", {"stage": "writer", "message": f"Writer 正在撰写第 {revision_rounds} 轮修订稿..."})
                report, audit, rev_tokens = await self.writer.write_report(
                    plan,
                    findings,
                    previous_draft=report,
                    revision_feedback=feedback_text,
                )
                total_tokens += rev_tokens
                await emit("writer_done", {
                    "round": revision_rounds,
                    "verified_urls": len(audit.verified_urls),
                    "removed_fake_urls": len(audit.removed_fake_urls),
                })

        research_sum_ms = sum(f.elapsed_ms for f in findings)
        total_tokens += sum(f.tokens for f in findings)
        total_elapsed_ms = int((time.perf_counter() - t_all) * 1000)

        return PipelineResult(
            plan=plan,
            findings=findings,
            report_markdown=report,
            citation_audit=audit,
            critic_reviews=critic_reviews,
            revision_rounds=revision_rounds,
            total_tokens=total_tokens,
            total_elapsed_ms=total_elapsed_ms,
            research_wall_ms=research_wall_ms,
            research_sum_ms=research_sum_ms,
        )
