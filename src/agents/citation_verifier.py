from dataclasses import dataclass
import re

URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"'）】》，。；：！？]+")


@dataclass(frozen=True)
class CitationAudit:
    verified_urls: list[str]
    removed_fake_urls: list[str]
    cleaned_markdown: str


def verify_report_citations(
    report_markdown: str,
    allowed_urls: set[str],
    sources_catalog: list[tuple[str, str]],
) -> CitationAudit:
    """Verify every URL in the generated report against real fetched/searched URLs."""
    verified: list[str] = []
    removed: list[str] = []

    def _check_url(match: re.Match[str]) -> str:
        full_match = match.group(0)
        raw_url = full_match.rstrip(".,;:!?")
        trailing = full_match[len(raw_url) :]
        if raw_url in allowed_urls:
            if raw_url not in verified:
                verified.append(raw_url)
            return full_match
        if raw_url not in removed:
            removed.append(raw_url)
        return "[未核验链接已移除]" + trailing

    cleaned = URL_PATTERN.sub(_check_url, report_markdown)

    # Append a grounded, verified reference list at the bottom
    if sources_catalog:
        ref_lines = ["", "---", "## 参考来源（已核验真实链接）", ""]
        seen: set[str] = set()
        idx = 1
        for title, url in sources_catalog:
            if url in seen:
                continue
            seen.add(url)
            safe_title = (title or "").strip() or url
            ref_lines.append(f"{idx}. [{safe_title}]({url})")
            idx += 1
        cleaned = cleaned.rstrip() + "\n" + "\n".join(ref_lines) + "\n"

    return CitationAudit(
        verified_urls=verified,
        removed_fake_urls=removed,
        cleaned_markdown=cleaned,
    )
