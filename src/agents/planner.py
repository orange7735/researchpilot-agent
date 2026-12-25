from typing import Any
from pydantic import BaseModel, Field
from src.agents.json_utils import call_json_with_retry


class SubQuestion(BaseModel):
    id: str = Field(..., min_length=1, description="子问题编号，如 Q1")
    question: str = Field(..., min_length=1, description="具体调研子问题")
    search_query: str = Field(..., min_length=1, description="适合搜索引擎检索的关键词短语")
    focus: str = Field("", description="该子问题需要重点核实的维度或指标")


class ResearchPlan(BaseModel):
    topic: str = Field("调研报告", min_length=1)
    objective: str = Field(..., min_length=1, description="本次调研的整体目标")
    sub_questions: list[SubQuestion] = Field(..., min_length=1, max_length=6)


PLANNER_SYSTEM_PROMPT = """你是一名资深的行业与技术调研规划师（Planner Agent）。
请将用户的复杂调研主题拆解为 3~5 个互相独立、维度互补的子问题（覆盖概念原理、性能/数据对比、落地实践与局限风险），输出严格符合 JSON 格式的规划方案。
注意：JSON 字符串值内部如需引用词汇，请使用中文引号「」或单引号，避免出现未转义的英文双引号。

输出 JSON 结构示例：
{
  "topic": "原始调研主题",
  "objective": "一句概括本次调研要回答的核心决策问题",
  "sub_questions": [
    {
      "id": "Q1",
      "question": "具体的调研子问题",
      "search_query": "简洁精确的搜索关键词",
      "focus": "需要重点收集的数据或事实维度"
    }
  ]
}"""


class PlannerAgent:
    """Decomposes a complex topic into structured sub-questions for parallel research."""

    def __init__(self, client: Any, model: str = "deepseek-chat") -> None:
        self.client = client
        self.model = model

    async def plan(self, topic: str, *, max_questions: int = 4) -> tuple[ResearchPlan, int]:
        plan, tokens = await call_json_with_retry(
            self.client,
            model=self.model,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=f"调研主题：{topic}\n请拆解不超过 {max_questions} 个核心子问题，以 JSON 返回。",
            schema_cls=ResearchPlan,
            max_retries=2,
        )
        if not plan.topic or plan.topic == "调研报告":
            plan = plan.model_copy(update={"topic": topic})
        return plan, tokens
