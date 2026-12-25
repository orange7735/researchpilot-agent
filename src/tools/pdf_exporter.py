import html
from pathlib import Path
import re
import subprocess
import tempfile

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def _find_browser() -> Path | None:
    for p in BROWSER_CANDIDATES:
        if p.exists():
            return p
    return None


def _inline_fmt(text: str) -> str:
    s = html.escape(text)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^\)]+)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return s


def markdown_to_print_html(md_text: str, title: str = "ResearchPilot Report") -> str:
    lines = md_text.replace("\r\n", "\n").splitlines()
    parts: list[str] = []
    in_list = False
    in_table = False
    is_header = False

    def close_blocks() -> None:
        nonlocal in_list, in_table
        if in_list:
            parts.append("</ul>")
            in_list = False
        if in_table:
            parts.append("</table>")
            in_table = False

    for raw in lines:
        line = raw.strip()
        if not line:
            close_blocks()
            continue
        if line.startswith("```"):
            continue
        if line == "---":
            close_blocks()
            parts.append("<hr />")
            continue
        if line.startswith("|") and line.endswith("|"):
            if in_list:
                parts.append("</ul>")
                in_list = False
            cells = [c.strip() for c in line[1:-1].split("|")]
            if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                is_header = False
                continue
            if not in_table:
                parts.append("<table>")
                in_table = True
                is_header = True
            tag = "th" if is_header else "td"
            parts.append("<tr>" + "".join(f"<{tag}>{_inline_fmt(c)}</{tag}>" for c in cells) + "</tr>")
            is_header = False
            continue
        if in_table:
            parts.append("</table>")
            in_table = False
        if line.startswith("- ") or line.startswith("* ") or re.match(r"^\d+\.\s+", line):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            item_text = re.sub(r"^([-*]|\d+\.)\s+", "", line)
            parts.append(f"<li>{_inline_fmt(item_text)}</li>")
            continue
        if in_list:
            parts.append("</ul>")
            in_list = False

        h_match = re.match(r"^(#{1,4})\s+(.+)$", line)
        if h_match:
            lvl = len(h_match.group(1))
            parts.append(f"<h{lvl}>{_inline_fmt(h_match.group(2))}</h{lvl}>")
        else:
            parts.append(f"<p>{_inline_fmt(line)}</p>")

    close_blocks()
    body = "\n".join(parts)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>{html.escape(title)}</title>
  <style>
    @page {{ size: A4; margin: 16mm 16mm 18mm 16mm; }}
    body {{ font-family: "Microsoft YaHei", "Segoe UI", sans-serif; color: #1e293b; font-size: 10.5pt; line-height: 1.65; }}
    h1 {{ font-size: 18pt; color: #0f172a; border-bottom: 2px solid #0284c7; padding-bottom: 6px; }}
    h2 {{ font-size: 13pt; color: #0369a1; border-bottom: 1px solid #cbd5e1; padding-bottom: 4px; margin-top: 16px; page-break-after: avoid; }}
    h3, h4 {{ font-size: 11pt; color: #0f172a; margin-top: 12px; page-break-after: avoid; }}
    p {{ margin: 5px 0; text-align: justify; }}
    ul {{ margin: 6px 0 10px 0; padding-left: 20px; }}
    li {{ margin: 4px 0; break-inside: avoid; }}
    table {{ width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 9.5pt; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }}
    th {{ background: #f1f5f9; color: #0f172a; }}
    code {{ font-family: Consolas, monospace; font-size: 9pt; background: #f1f5f9; padding: 1px 4px; border-radius: 3px; }}
    a {{ color: #0284c7; text-decoration: none; word-break: break-all; }}
    hr {{ border: none; border-top: 1px dashed #cbd5e1; margin: 14px 0; }}
  </style>
</head>
<body>{body}</body>
</html>"""


def export_markdown_to_pdf(md_text: str, pdf_path: Path, *, title: str = "ResearchPilot Report") -> Path | None:
    """Export Markdown report to A4 PDF via headless Chrome/Edge if available."""
    browser = _find_browser()
    if browser is None:
        return None

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    html_content = markdown_to_print_html(md_text, title=title)
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tmp:
        tmp.write(html_content)
        tmp_path = Path(tmp.name)

    try:
        res = subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                tmp_path.as_uri(),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and pdf_path.exists():
            return pdf_path
        return None
    finally:
        tmp_path.unlink(missing_ok=True)
