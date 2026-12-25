import asyncio
import time
from typing import Any, Awaitable, Callable
from pydantic import BaseModel, Field
from src.agents.planner import SubQuestion
from src.tools.web_fetcher import FetchedPage, fetch_pages_concurrently
from src.tools.web_search import SearchResult, search_multi_source


class SourceEvidence(BaseModel):
    title: str
    url: str
    source: str
    snippet: str


class ResearchFinding(BaseModel):
    question_id: str
    question: str
    search_query: str
    summary: str
    key_points: list[str]
    sources: list[SourceEvidence] = Field(default_factory=list)
    elapsed_ms: int
    tokens: int = 0


RESEARCHER_SYSTEM_PROMPT = """你是一名严谨的技术研究员（Researcher Agent）。
请优先依据提供给你的【联网检索与网页正文材料】回答分配给你的单一子问题：
1. 输出 3~5 条核心要点（用 `- ` 列表），关键事实后面尽量附上对应来源链接；
2. 严禁编造材料中不存在的 URL、star 数或测试指标；若材料不足请明确指出；
3. 语言简洁有信息密度。"""


def _extract_bullets(text: str) -> list[str]:
    points: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("- ") or s.startswith("* "):
            points.append(s[2:].strip())
    return points[:6] if points else [text.strip()[:160]]


SearchFn = Callable[[str], Awaitable[list[SearchResult]]]
FetchFn = Callable[[list[str]], Awaitable[dict[str, FetchedPage]]]


class ResearcherAgent:
    """Executes sub-question web search, HTML cleaning, and LLM synthesis concurrently."""

    def __init__(
        self,
        client: Any,
        *,
        model: str = "deepseek-chat",
        max_concurrency: int = 3,
        tavily_api_key: str = "",
        enable_web_search: bool = True,
        search_fn: SearchFn | None = None,
        fetch_fn: FetchFn | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.max_concurrency = max(1, max_concurrency)
        self.tavily_api_key = tavily_api_key
        self.enable_web_search = enable_web_search
        self._search_fn = search_fn
        self._fetch_fn = fetch_fn

    async def _gather_web_evidence(self, query: str) -> list[SourceEvidence]:
        if not self.enable_web_search:
            return []

        if self._search_fn is not None:
            raw_results = await self._search_fn(query)
        else:
            raw_results = await search_multi_source(
                query,
                tavily_api_key=self.tavily_api_key,
                max_per_source=2,
            )

        if not raw_results:
            return []

        top_results = raw_results[:4]
        urls = [r.url for r in top_results]
        if self._fetch_fn is not None:
            fetched_map = await self._fetch_fn(urls)
        else:
            fetched_map = await fetch_pages_concurrently(urls, max_concurrency=3, max_chars=1600)

        evidences: list[SourceEvidence] = []
        for r in top_results:
            page = fetched_map.get(r.url)
            body = page.clean_text if (page and page.fetch_ok and page.clean_text) else r.snippet
            evidences.append(
                SourceEvidence(
                    title=r.title,
                    url=r.url,
                    source=r.source,
                    snippet=body[:1600],
                )
            )
        return evidences

    async def research_one(
        self,
        item: SubQuestion,
        semaphore: asyncio.Semaphore,
    ) -> ResearchFinding:
        async with semaphore:
            t0 = time.perf_counter()
            evidences = await self._gather_web_evidence(item.search_query)

            if evidences:
                materials = "\n\n".join(
                    f"[{i}] ({ev.source}) {ev.title}\nURL: {ev.url}\n正文摘要: {ev.snippet}"
                    for i, ev in enumerate(evidences, start=1)
                )
            else:
                materials = "（本次未检索到外部网页结果，请仅基于通用原理做客观分析，并注明无实时网页引用。）"

            prompt = (
                f"子问题 ({item.id}): {item.question}\n"
                f"检索关键词: {item.search_query}\n"
                f"重点维度: {item.focus or '核心原理、优缺点与典型场景'}\n\n"
                f"【联网检索与网页正文材料】\n{materials}"
            )
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": RESEARCHER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            usage = getattr(response, "usage", None)
            tokens = int(usage.total_tokens) if usage and getattr(usage, "total_tokens", None) else 0
            content = (response.choices[0].message.content or "").strip()
            return ResearchFinding(
                question_id=item.id,
                question=item.question,
                search_query=item.search_query,
                summary=content,
                key_points=_extract_bullets(content),
                sources=evidences,
                elapsed_ms=elapsed_ms,
                tokens=tokens,
            )

    async def research_all(self, sub_questions: list[SubQuestion]) -> list[ResearchFinding]:
        semaphore = asyncio.Semaphore(self.max_concurrency)
        tasks = [self.research_one(item, semaphore) for item in sub_questions]
        return list(await asyncio.gather(*tasks))
