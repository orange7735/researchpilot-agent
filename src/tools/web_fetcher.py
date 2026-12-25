import asyncio
from dataclasses import dataclass
import re
from bs4 import BeautifulSoup
import httpx
import trafilatura


@dataclass(frozen=True)
class FetchedPage:
    url: str
    title: str
    clean_text: str
    fetch_ok: bool
    error: str = ""


def extract_clean_text(html_content: str, *, max_chars: int = 2200) -> tuple[str, str]:
    """Extract clean article text (stripping nav/ads/scripts) and page title."""
    soup = BeautifulSoup(html_content, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside"]):
        tag.decompose()
    stripped_html = str(soup)

    # Primary extractor: trafilatura removes remaining boilerplate
    extracted = trafilatura.extract(
        stripped_html,
        include_comments=False,
        include_tables=True,
        no_fallback=False,
    )
    if extracted and len(extracted.strip()) >= 80:
        cleaned = re.sub(r"\n{3,}", "\n\n", extracted.strip())
        return title, cleaned[:max_chars]

    for tag in soup(["header"]):
        tag.decompose()
    raw_text = soup.get_text("\n", strip=True)
    lines = [ln.strip() for ln in raw_text.splitlines() if len(ln.strip()) >= 8]
    cleaned = "\n".join(lines)
    return title, cleaned[:max_chars]


async def fetch_one_page(
    client: httpx.AsyncClient,
    url: str,
    semaphore: asyncio.Semaphore,
    *,
    max_chars: int = 2200,
) -> FetchedPage:
    async with semaphore:
        try:
            resp = await client.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ResearchPilot/1.0)"},
                timeout=8.0,
            )
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            if "html" not in content_type and "text" not in content_type:
                return FetchedPage(url=url, title="", clean_text="", fetch_ok=False, error=f"不支持的内容类型: {content_type}")
            title, clean_text = extract_clean_text(resp.text, max_chars=max_chars)
            return FetchedPage(url=url, title=title, clean_text=clean_text, fetch_ok=bool(clean_text))
        except Exception as exc:
            return FetchedPage(url=url, title="", clean_text="", fetch_ok=False, error=str(exc))


async def fetch_pages_concurrently(
    urls: list[str],
    *,
    max_concurrency: int = 4,
    max_chars: int = 2200,
    client: httpx.AsyncClient | None = None,
) -> dict[str, FetchedPage]:
    """Fetch and clean multiple URLs concurrently, keyed by URL."""
    unique_urls = list(dict.fromkeys(urls))
    if not unique_urls:
        return {}

    owns_client = client is None
    active_client = client or httpx.AsyncClient(follow_redirects=True)
    semaphore = asyncio.Semaphore(max(1, max_concurrency))
    try:
        pages = await asyncio.gather(
            *[fetch_one_page(active_client, u, semaphore, max_chars=max_chars) for u in unique_urls]
        )
        return {p.url: p for p in pages}
    finally:
        if owns_client:
            await active_client.aclose()
