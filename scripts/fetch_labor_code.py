"""Download the Russian Labor Code (Трудовой кодекс РФ) article by article.

Source: the public consolidated text on consultant.ru. Official texts of laws
are not protected by copyright in Russia (Civil Code, art. 1259 p. 6). Only the
law text is kept: editorial notes, amendment references and commentary blocks
are dropped.

Raw HTML pages are cached in --raw, so a re-run only parses. Requests are
spaced out (about one per 1.5 s) and the robots.txt of the site allows these
pages.

Usage:
    python scripts/fetch_labor_code.py --raw data/raw --out src/tk_rag/data/labor_code.jsonl
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

BASE = "https://www.consultant.ru"
TOC_PATH = "/document/cons_doc_LAW_34683/"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)

LINK_RE = re.compile(
    r'<a[^>]+href="(/document/cons_doc_LAW_34683/[0-9a-f]{20,}/)"[^>]*>(.*?)</a>',
    re.S,
)
EDITION_RE = re.compile(r"ред\. от (\d{2}\.\d{2}\.\d{4})")
ARTICLE_RE = re.compile(r"^Статья\s+(\d+(?:\.\d+)*)\.?\s*(.*)$")


def fetch(url: str, attempts: int = 5) -> str:
    delay = 5.0
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            if "captcha" in body.lower() and "document-page__content" not in body:
                raise RuntimeError(f"captcha page returned for {url}")
            return body
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 429) or exc.code >= 500:
                print(f"  HTTP {exc.code}, retry {attempt} in {delay:.0f}s", file=sys.stderr)
            else:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"  {exc}, retry {attempt} in {delay:.0f}s", file=sys.stderr)
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"giving up on {url}")


def clean_text(raw: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", raw))
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


class ArticleParser(HTMLParser):
    """Collects the title and paragraphs of one article page.

    Skips amendment notes (div.document__edit) and editorial inserts
    (div.document__insert), which are not part of the law text.
    """

    SKIP_CLASSES = ("document__edit", "document__insert")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_content = False
        self.content_depth = 0
        self.skip_depth = 0
        self.block: list[str] | None = None
        self.block_tag = ""
        self.title = ""
        self.paragraphs: list[str] = []
        self.done = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.done:
            return
        cls = dict(attrs).get("class") or ""
        if not self.in_content:
            if tag == "div" and "document-page__content" in cls:
                self.in_content = True
                self.content_depth = 1
            return
        if tag == "div":
            self.content_depth += 1
            if self.skip_depth:
                self.skip_depth += 1
            elif any(c in cls for c in self.SKIP_CLASSES):
                self.skip_depth = 1
            return
        if self.skip_depth:
            return
        if tag in ("h1", "p", "td", "th") and self.block is None:
            self.block = []
            self.block_tag = tag
        elif tag == "br" and self.block is not None:
            self.block.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self.done or not self.in_content:
            return
        if tag == "div":
            self.content_depth -= 1
            if self.skip_depth:
                self.skip_depth -= 1
            if self.content_depth == 0:
                self.done = True
            return
        if self.block is not None and tag == self.block_tag:
            text = re.sub(r"\s+", " ", "".join(self.block).replace("\xa0", " ")).strip()
            if text:
                if self.block_tag == "h1" and not self.title:
                    self.title = text
                else:
                    self.paragraphs.append(text)
            self.block = None
            self.block_tag = ""

    def handle_data(self, data: str) -> None:
        if self.in_content and not self.skip_depth and self.block is not None:
            self.block.append(data)


def parse_toc(toc_html: str) -> list[dict]:
    """Return the articles in TOC order with their part, section and chapter."""
    part = section = chapter = ""
    articles: list[dict] = []
    seen: set[str] = set()
    for href, label in LINK_RE.findall(toc_html):
        text = clean_text(label)
        if text.startswith("Часть"):
            part = text
        elif text.startswith("Раздел"):
            section = text
        elif text.startswith("Глава"):
            chapter = text
        elif text.startswith("Статья"):
            match = ARTICLE_RE.match(text)
            if not match or href in seen:
                continue
            seen.add(href)
            articles.append(
                {
                    "number": match.group(1),
                    "toc_title": match.group(2).strip(),
                    "part": part,
                    "section": section,
                    "chapter": chapter,
                    "url": BASE + href,
                }
            )
    return articles


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("src/tk_rag/data/labor_code.jsonl"))
    ap.add_argument("--pause", type=float, default=1.5, help="seconds between requests")
    args = ap.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)

    toc_file = args.raw / "toc.html"
    if not toc_file.exists():
        toc_file.write_text(fetch(BASE + TOC_PATH), encoding="utf-8")
    toc_html = toc_file.read_text(encoding="utf-8")
    edition = EDITION_RE.search(toc_html)
    articles = parse_toc(toc_html)
    print(f"{len(articles)} articles in the table of contents", file=sys.stderr)

    records = []
    for i, art in enumerate(articles, 1):
        page_file = args.raw / f"{art['url'].rstrip('/').rsplit('/', 1)[1]}.html"
        if not page_file.exists():
            page_file.write_text(fetch(art["url"]), encoding="utf-8")
            time.sleep(args.pause + random.uniform(0, 0.8))
            if i % 25 == 0:
                print(f"  fetched {i}/{len(articles)}", file=sys.stderr)
        parser = ArticleParser()
        parser.feed(page_file.read_text(encoding="utf-8"))
        page_title = re.sub(r"^ТК РФ\s+", "", parser.title)
        title_match = ARTICLE_RE.match(page_title) if page_title else None
        title = title_match.group(2).strip() if title_match else art["toc_title"]
        text = "\n".join(parser.paragraphs)
        repealed = bool(re.match(r"^Утратила силу", title + " " + text))
        records.append(
            {
                "number": art["number"],
                "title": title,
                "part": art["part"],
                "section": art["section"],
                "chapter": art["chapter"],
                "text": text,
                "repealed": repealed,
                "url": art["url"],
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    meta = {
        "source": BASE + TOC_PATH,
        "edition": edition.group(1) if edition else None,
        "articles": len(records),
        "repealed": sum(r["repealed"] for r in records),
    }
    meta_file = args.out.with_suffix(".meta.json")
    meta_file.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(meta, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
