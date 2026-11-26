#!/usr/bin/env python3
"""Build standalone, TDCommons-ready DEFENSIVE_DISCLOSURE.pdf from DEFENSIVE_DISCLOSURE.md.

Pure Python 3 standard library (zero pip dependencies, zero external URLs/CDNs).
Converts Markdown (headings, tables, fenced code/equation blocks, blockquotes,
nested ordered/unordered lists, horizontal rules, inline code/bold/italic/links)
into clean print-styled HTML and invokes headless Microsoft Edge (or Chromium/Chrome)
to render DEFENSIVE_DISCLOSURE.pdf.

Usage:
  python -B scripts/build_disclosure_pdf.py
  python -B scripts/build_disclosure_pdf.py --input DEFENSIVE_DISCLOSURE.md --output DEFENSIVE_DISCLOSURE.pdf
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "DEFENSIVE_DISCLOSURE.md"
DEFAULT_OUTPUT = REPO_ROOT / "DEFENSIVE_DISCLOSURE.pdf"


def slugify(text: str) -> str:
    """Generate GitHub-compatible heading anchor IDs."""
    plain = re.sub(r"`([^`]*)`", r"\1", text)
    plain = re.sub(r"\*\*([^*]+)\*\*", r"\1", plain)
    plain = re.sub(r"\*([^*]+)\*", r"\1", plain)
    plain = plain.strip().lower()
    out: List[str] = []
    for ch in plain:
        if ch.isalnum() or ch in (" ", "-"):
            out.append(ch)
    return "".join(out).replace(" ", "-")


def format_inline(raw: str) -> str:
    """Format inline Markdown (code spans, links, bold+italic, bold, italic)."""
    code_slots: List[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_slots)
        code_slots.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, raw)
    text = html.escape(text, quote=False)

    # Links: [label](target)
    def _link_repl(m: re.Match[str]) -> str:
        lbl = m.group(1)
        tgt = m.group(2).strip()
        if tgt.startswith("#"):
            return f'<a href="{html.escape(tgt, quote=True)}">{lbl}</a>'
        return f'<span class="file-ref">{lbl}</span>'

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link_repl, text)

    # Bold + italic, bold, italic
    text = re.sub(r"\*\*\*([^*]+)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)

    for idx, snippet in enumerate(code_slots):
        text = text.replace(f"\x00CODE{idx}\x00", snippet)
    return text


def split_table_row(line: str) -> List[str]:
    """Split a Markdown pipe table row respecting escaped pipes."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: List[str] = []
    cur: List[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            cur.append("|")
            i += 2
        elif s[i] == "|":
            cells.append("".join(cur).strip())
            cur = []
            i += 1
        else:
            cur.append(s[i])
            i += 1
    cells.append("".join(cur).strip())
    return cells


def parse_alignments(sep_line: str) -> List[str]:
    aligns: List[str] = []
    for cell in split_table_row(sep_line):
        c = cell.strip()
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = split_table_row(s)
    if not cells:
        return False
    return all(bool(re.fullmatch(r":?-{2,}:?", c.strip())) for c in cells)


def markdown_to_html(md_text: str) -> str:
    """Convert Markdown document to semantic HTML5."""
    lines = md_text.splitlines()
    n = len(lines)
    i = 0
    out: List[str] = []
    list_stack: List[Tuple[str, int]] = []  # (tag 'ul'|'ol', indent)

    def close_lists(target_indent: int = -1) -> None:
        while list_stack and list_stack[-1][1] >= target_indent:
            tag, _ = list_stack.pop()
            out.append(f"</{tag}>")

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line
        if not stripped:
            close_lists(-1)
            i += 1
            continue

        # Fenced code / equation block
        if stripped.startswith("```"):
            close_lists(-1)
            lang = stripped[3:].strip().lower()
            code_lines: List[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            cls = "eq-block" if lang in ("text", "") else f"code-block lang-{html.escape(lang)}"
            body = html.escape("\n".join(code_lines))
            out.append(f'<pre class="{cls}"><code>{body}</code></pre>')
            continue

        # Horizontal rule
        if re.fullmatch(r"[-*_]{3,}", stripped):
            close_lists(-1)
            out.append("<hr />")
            i += 1
            continue

        # ATX Heading
        hm = re.match(r"^(#{1,6})\s+(.*)$", line)
        if hm:
            close_lists(-1)
            lvl = len(hm.group(1))
            title_raw = hm.group(2).strip()
            hid = slugify(title_raw)
            out.append(f'<h{lvl} id="{html.escape(hid, quote=True)}">{format_inline(title_raw)}</h{lvl}>')
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            close_lists(-1)
            bq_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append(f"<blockquote><p>{format_inline(' '.join(bq_lines))}</p></blockquote>")
            continue

        # Pipe Table
        if "|" in line and i + 1 < n and is_table_sep(lines[i + 1]):
            close_lists(-1)
            headers = split_table_row(line)
            aligns = parse_alignments(lines[i + 1])
            i += 2
            rows: List[List[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append(split_table_row(lines[i]))
                i += 1
            tbl: List[str] = ['<div class="table-wrap"><table><thead><tr>']
            for idx, hcell in enumerate(headers):
                al = aligns[idx] if idx < len(aligns) else "left"
                tbl.append(f'<th style="text-align:{al}">{format_inline(hcell)}</th>')
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for idx in range(len(headers)):
                    val = r[idx] if idx < len(r) else ""
                    al = aligns[idx] if idx < len(aligns) else "left"
                    tbl.append(f'<td style="text-align:{al}">{format_inline(val)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Unordered or ordered list item
        lm = re.match(r"^(\s*)(?:([-*+])|(\d+)\.)\s+(.*)$", line)
        if lm:
            indent = len(lm.group(1))
            tag = "ul" if lm.group(2) else "ol"
            item_parts = [lm.group(4).strip()]
            i += 1
            # Continuation indented lines (paragraphs or inline fenced blocks inside list item)
            while i < n:
                nxt = lines[i]
                nxt_strip = nxt.strip()
                if not nxt_strip:
                    break
                if re.match(r"^\s*(?:[-*+]|\d+\.)\s+", nxt):
                    break
                if nxt_strip.startswith(("#", ">", "---")):
                    break
                if nxt_strip.startswith("```"):
                    # Keep code block attached to list item
                    lang = nxt_strip[3:].strip().lower()
                    c_lines: List[str] = []
                    i += 1
                    while i < n and not lines[i].strip().startswith("```"):
                        c_lines.append(lines[i])
                        i += 1
                    if i < n:
                        i += 1
                    cls = "eq-block" if lang in ("text", "") else f"code-block lang-{html.escape(lang)}"
                    item_parts.append(
                        f'\x01RAW<pre class="{cls}"><code>{html.escape(chr(10).join(c_lines))}</code></pre>'
                    )
                    continue
                if len(nxt) - len(nxt.lstrip(" ")) > indent:
                    item_parts.append(nxt_strip)
                    i += 1
                    continue
                break

            # Manage list stack
            while list_stack and list_stack[-1][1] > indent:
                old_tag, _ = list_stack.pop()
                out.append(f"</{old_tag}>")
            if not list_stack or list_stack[-1][1] < indent:
                list_stack.append((tag, indent))
                out.append(f"<{tag}>")
            elif list_stack[-1][0] != tag:
                old_tag, _ = list_stack.pop()
                out.append(f"</{old_tag}>")
                list_stack.append((tag, indent))
                out.append(f"<{tag}>")

            rendered_chunks: List[str] = []
            text_buf: List[str] = []
            for part in item_parts:
                if part.startswith("\x01RAW"):
                    if text_buf:
                        rendered_chunks.append(format_inline(" ".join(text_buf)))
                        text_buf = []
                    rendered_chunks.append(part[4:])
                else:
                    text_buf.append(part)
            if text_buf:
                rendered_chunks.append(format_inline(" ".join(text_buf)))
            out.append(f"<li>{''.join(rendered_chunks)}</li>")
            continue

        # Standard paragraph
        close_lists(-1)
        para_lines = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            ns = nxt.strip()
            if (
                not ns
                or ns.startswith(("#", "```", ">"))
                or re.fullmatch(r"[-*_]{3,}", ns)
                or re.match(r"^\s*(?:[-*+]|\d+\.)\s+", nxt)
                or ("|" in nxt and i + 1 < n and is_table_sep(lines[i + 1]))
            ):
                break
            para_lines.append(ns)
            i += 1
        out.append(f"<p>{format_inline(' '.join(para_lines))}</p>")

    close_lists(-1)
    return "\n".join(out)


PRINT_CSS = """
@page {
  size: A4 portrait;
  margin: 15mm 14mm 16mm 14mm;
}
* {
  box-sizing: border-box;
}
html, body {
  margin: 0;
  padding: 0;
  color: #16202a;
  background: #ffffff;
  font-family: 'Segoe UI', 'Liberation Sans', 'Helvetica Neue', Arial, sans-serif;
  font-size: 9.2pt;
  line-height: 1.44;
}
.doc-banner {
  border-top: 4px solid #163a5f;
  border-bottom: 1px solid #cbd5e1;
  padding: 8px 0 10px 0;
  margin-bottom: 12px;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 7.8pt;
  color: #475569;
  letter-spacing: 0.03em;
  text-transform: uppercase;
}
.doc-banner strong {
  color: #163a5f;
}
h1 {
  font-size: 16.5pt;
  line-height: 1.2;
  color: #0f2942;
  margin: 0 0 10px 0;
  padding-bottom: 6px;
  border-bottom: 2px solid #163a5f;
  break-after: avoid;
}
h2 {
  font-size: 12pt;
  line-height: 1.25;
  color: #163a5f;
  margin: 16px 0 7px 0;
  padding-bottom: 3px;
  border-bottom: 1px solid #cbd5e1;
  break-after: avoid;
}
h3 {
  font-size: 10.2pt;
  line-height: 1.3;
  color: #1e3a5f;
  margin: 11px 0 5px 0;
  break-after: avoid;
}
h4 {
  font-size: 9.5pt;
  color: #334155;
  margin: 8px 0 4px 0;
  break-after: avoid;
}
p {
  margin: 0 0 6.5px 0;
  text-align: left;
  orphans: 3;
  widows: 3;
}
ul, ol {
  margin: 3px 0 7px 0;
  padding-left: 18px;
}
li {
  margin: 2.5px 0;
}
hr {
  border: none;
  border-top: 1px solid #d8e0e8;
  margin: 11px 0;
}
blockquote {
  margin: 8px 0 10px 0;
  padding: 8px 11px;
  background: #f4f7fb;
  border-left: 3.5px solid #163a5f;
  border-radius: 0 3px 3px 0;
  font-size: 8.8pt;
  break-inside: avoid;
}
blockquote p:last-child {
  margin-bottom: 0;
}
code {
  font-family: 'Cascadia Mono', 'Consolas', 'DejaVu Sans Mono', monospace;
  font-size: 8.2pt;
  background: #f1f5f9;
  color: #0f2942;
  padding: 0.5px 3px;
  border-radius: 2.5px;
}
pre {
  margin: 6px 0 8px 0;
  padding: 7px 10px;
  background: #f8fafc;
  border: 1px solid #d8e1eb;
  border-left: 3px solid #2b6cb0;
  border-radius: 3px;
  overflow-x: hidden;
  white-space: pre-wrap;
  word-break: break-word;
  break-inside: avoid;
}
pre code {
  background: transparent;
  padding: 0;
  font-size: 8pt;
  line-height: 1.38;
  color: #0f172a;
}
.table-wrap {
  margin: 7px 0 10px 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8pt;
  line-height: 1.32;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
}
th {
  background: #163a5f;
  color: #ffffff;
  font-weight: 600;
  padding: 4.5px 6px;
  border: 1px solid #163a5f;
  vertical-align: top;
}
td {
  padding: 4px 6px;
  border: 1px solid #cbd5e1;
  vertical-align: top;
  word-wrap: break-word;
}
tbody tr:nth-child(even) td {
  background: #f8fafc;
}
a {
  color: #1d4ed8;
  text-decoration: none;
}
.file-ref {
  font-weight: 600;
  color: #1e3a5f;
}
.doc-footer {
  margin-top: 16px;
  padding-top: 8px;
  border-top: 1px solid #cbd5e1;
  font-size: 7.8pt;
  color: #475569;
  text-align: center;
}
"""


def build_html_document(md_text: str) -> str:
    body_html = markdown_to_html(md_text)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        "  <title>From Atoms to Acoustics — Defensive Technical Prior-Art Disclosure (v1.0.0)</title>\n"
        f"  <style>{PRINT_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '  <div class="doc-banner">'
        "<span><strong>Public Defensive Prior-Art Disclosure</strong> &middot; TDCommons / USPTO / EPO NPL</span>"
        "<span>v1.0.0 &middot; 2026-11-26 &middot; CC0 1.0 / CC-BY-4.0</span>"
        "</div>\n"
        f"{body_html}\n"
        '  <div class="doc-footer">'
        "From Atoms to Acoustics (v1.0.0) &mdash; Author: Jonas H&ouml;ppner (ORCID: 0009-0004-4311-7708) &mdash; "
        "Document License: CC0 1.0 Universal / CC-BY-4.0 (Enabling Public Prior Art)"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


def find_browser_executable(explicit: Optional[str]) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified browser executable not found: {p}")

    candidates: List[Path] = []
    pf_x86 = os.environ.get("PROGRAMFILES(X86)")
    pf = os.environ.get("PROGRAMFILES")
    if pf_x86:
        candidates.append(Path(pf_x86) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        candidates.append(Path(pf_x86) / "Google" / "Chrome" / "Application" / "chrome.exe")
    if pf:
        candidates.append(Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        candidates.append(Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe")

    for name in ("msedge", "microsoft-edge", "chromium", "chromium-browser", "google-chrome", "chrome"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "No headless Chromium/Edge browser found. Install Microsoft Edge or Chromium, or pass --browser <path>."
    )


def render_pdf(md_path: Path, pdf_path: Path, browser_override: Optional[str]) -> int:
    md_text = md_path.read_text(encoding="utf-8")
    html_doc = build_html_document(md_text)
    browser = find_browser_executable(browser_override)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="disclosure_pdf_") as tmp:
        tmp_dir = Path(tmp)
        html_file = tmp_dir / "disclosure.html"
        profile_dir = tmp_dir / "edge_profile"
        html_file.write_text(html_doc, encoding="utf-8")
        file_uri = html_file.resolve().as_uri()

        cmd = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={pdf_path.resolve()}",
            file_uri,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode != 0 or not pdf_path.is_file():
            sys.stderr.write(f"[FAIL] Browser PDF export failed (rc={proc.returncode}):\n{proc.stderr}\n")
            return 1

    raw = pdf_path.read_bytes()
    if not raw.startswith(b"%PDF-"):
        sys.stderr.write(f"[FAIL] Output {pdf_path} does not start with %PDF- header.\n")
        return 1
    if len(raw) < 20_000:
        sys.stderr.write(f"[FAIL] Output {pdf_path} is unexpectedly small ({len(raw)} bytes).\n")
        return 1

    print(f"[OK] Built {pdf_path.name} ({len(raw):,} bytes, header=%PDF-) via {browser.name}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile DEFENSIVE_DISCLOSURE.md to standalone TDCommons-ready DEFENSIVE_DISCLOSURE.pdf."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Source Markdown file.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output PDF file.")
    parser.add_argument("--browser", type=str, default=None, help="Optional explicit Edge/Chrome executable path.")
    args = parser.parse_args(argv)
    return render_pdf(args.input.resolve(), args.output.resolve(), args.browser)


if __name__ == "__main__":
    raise SystemExit(main())
