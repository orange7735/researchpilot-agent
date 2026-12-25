import asyncio
from dataclasses import dataclass
from typing import Any
import xml.etree.ElementTree as ET
import httpx


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str  # "tavily" | "github" | "hackernews" | "arxiv"


async def search_tavily(
    client: httpx.AsyncClient,
    query: str,
    api_key: str,
    *,
    max_results: int = 4,
) -> list[SearchResult]:
    resp = await client.post(
        "https://api.tavily.com/search",
        json={
            "api_key": api_key,
            "query": query,
            "max_results": max_results,
            "include_raw_content": False,
        },
        timeout=10.0,
    )
    resp.raise_for_status()
    data = resp.json()
    results: list[SearchResult] = []
    for item in data.get("results", []):
        url = (item.get("url") or "").strip()
        if not url:
            continue
        results.append(
            SearchResult(
                title=(item.get("title") or url).strip(),
                url=url,
                snippet=(item.get("content") or "").strip()[:500],
                source="tavily",
            )
        )
    return results


async def search_github_repos(
    client: httpx.AsyncClient,
    query: str,
    *,
    max_results: int = 3,
) -> list[SearchResult]:
    resp = await client.get(
        "https://api.github.com/search/repositories",
        params={"q": query, "sort": "stars", "order": "desc", "per_page": max_results},
        headers={"Accept": "application/vnd.github+json", "User-Agent": "ResearchPilot/1.0"},
        timeout=8.0,
    )
    resp.raise_for_status()
    items = resp.json().get("items", [])
    results: list[SearchResult] = []
    for repo in items:
        url = (repo.get("html_url") or "").strip()
        if not url:
            continue
        stars = repo.get("stargazers_count", 0)
        desc = (repo.get("description") or "无描述").strip()
        results.append(
            SearchResult(
                title=f"{repo.get('full_name', url)} (★{stars})",
                url=url,
                snippet=f"GitHub 开源项目 ({stars} stars): {desc}",
                source="github",
            )
        )
    return results


async def search_hackernews(
    client: httpx.AsyncClient,
    query: str,
    *,
    max_results: int = 3,
) -> list[SearchResult]:
    resp = await client.get(
        "https://hn.algolia.com/api/v1/search",
        params={"query": query, "tags": "story", "hitsPerPage": max_results},
        timeout=8.0,
    )
    resp.raise_for_status()
    hits = resp.json().get("hits", [])
    results: list[SearchResult] = []
    for h in hits:
        url = (h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID', '')}").strip()
        title = (h.get("title") or "").strip()
        if not title or not url:
            continue
        points = h.get("points") or 0
        comments = h.get("num_comments") or 0
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=f"Hacker News 讨论 (points={points}, comments={comments}): {title}",
                source="hackernews",
            )
        )
    return results


async def search_arxiv(
    client: httpx.AsyncClient,
    query: str,
    *,
    max_results: int = 2,
) -> list[SearchResult]:
    resp = await client.get(
        "https://export.arxiv.org/api/query",
        params={"search_query": f"all:{query}", "start": 0, "max_results": max_results},
        timeout=8.0,
    )
    resp.raise_for_status()
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(resp.text)
    results: list[SearchResult] = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        id_el = entry.find("atom:id", ns)
        summary_el = entry.find("atom:summary", ns)
        if title_el is None or id_el is None:
            continue
        title = " ".join((title_el.text or "").split())
        url = (id_el.text or "").strip()
        summary = " ".join(((summary_el.text if summary_el is not None else "") or "").split())
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=f"arXiv 论文摘要: {summary[:420]}",
                source="arxiv",
            )
        )
    return results


async def search_multi_source(
    query: str,
    *,
    tavily_api_key: str = "",
    max_per_source: int = 2,
    client: httpx.AsyncClient | None = None,
) -> list[SearchResult]:
    """Search multiple public sources concurrently and deduplicate by URL."""
    owns_client = client is None
    active_client = client or httpx.AsyncClient(follow_redirects=True)
    try:
        coros: list[Any] = []
        if tavily_api_key:
            coros.append(search_tavily(active_client, query, tavily_api_key, max_results=max_per_source + 2))
        coros.extend([
            search_github_repos(active_client, query, max_results=max_per_source),
            search_hackernews(active_client, query, max_results=max_per_source),
            search_arxiv(active_client, query, max_results=max_per_source),
        ])

        raw_batches = await asyncio.gather(*coros, return_exceptions=True)
        seen_urls: set[str] = set()
        merged: list[SearchResult] = []
        for batch in raw_batches:
            if isinstance(batch, BaseException):
                continue
            for item in batch:
                if item.url not in seen_urls:
                    seen_urls.add(item.url)
                    merged.append(item)
        return merged
    finally:
        if owns_client:
            await active_client.aclose()
