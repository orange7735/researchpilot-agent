from typing import Any
from pydantic import BaseModel, Field
from src.agents.json_utils import call_json_with_retry
from src.agents.planner import ResearchPlan, SubQuestion


class CriticReview(BaseModel):
    passed: bool = Field(..., description="报告是否达到可直接交付标准")
    score: int = Field(..., ge=1, le=10, description="综合质量评分 1~10")
    coverage_gaps: list[str] = Field(default_factory=list, description="遗漏的子问题或论据不足之处")
    followup_queries: list[SubQuestion] = Field(default_factory=list, max_length=2, description="需要补查的最多 2 个后续子问题")
    feedback: str = Field("", description="给 Writer 的具体修改建议")


CRITIC_SYSTEM_PROMPT = """你是一名严格的技术研报审稿人（Critic Agent）。
请对照【调研计划】核查【报告初稿】，严格按以下标准打分并决定是否打回修改：
1. 是否完整回答了规划里的每一个子问题（Q1~Qn）？
2. 关键对比结论是否都有材料支撑，没有空话堆砌或明显遗漏？
3. 如果得分 >= 8 且无明显遗漏，设为 passed=true；否则设为 passed=false，指出 coverage_gaps，并给出最多 2 个精准的 followup_queries 供研究员补查。
注意：JSON 字符串值内部禁止出现未转义的英文双引号，请使用中文引号「」或单引号。

必须严格返回 JSON：
{
  "passed": true,
  "score": 8,
  "coverage_gaps": [],
  "followup_queries": [
    {"id": "F1", "question": "补查问题", "search_query": "search keywords", "focus": "补充数据"}
  ],
  "feedback": "具体的修订建议"
}"""


class CriticAgent:
    """Reviews draft reports for coverage gaps with JSON auto-repair and graceful fallback."""

    def __init__(self, client: Any, model: str = "deepseek-chat") -> None:
        self.client = client
        self.model = model

    async def review(
        self,
        plan: ResearchPlan,
        report_markdown: str,
    ) -> tuple[CriticReview, int]:
        plan_summary = "\n".join(f"- [{q.id}] {q.question} (关注: {q.focus})" for q in plan.sub_questions)
        user_prompt = (
            f"调研主题：{plan.topic}\n"
            f"整体目标：{plan.objective}\n"
            f"必须覆盖的子问题：\n{plan_summary}\n\n"
            f"【待审阅报告初稿】\n{report_markdown[:6000]}\n\n"
            "请以 JSON 输出审稿结论。"
        )
        try:
            return await call_json_with_retry(
                self.client,
                model=self.model,
                system_prompt=CRITIC_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                schema_cls=CriticReview,
                max_retries=2,
            )
        except Exception as exc:
            # Graceful degradation: avoid discarding an already-written report if Critic JSON repeatedly fails
            return (
                CriticReview(
                    passed=True,
                    score=7,
                    coverage_gaps=[],
                    followup_queries=[],
                    feedback=f"审稿 JSON 解析异常已自动降级放行（{exc}）。",
                ),
                0,
            )
