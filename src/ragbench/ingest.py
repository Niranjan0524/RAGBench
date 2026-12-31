"""Extract source-addressable blocks from verified local pilot documents."""

import hashlib
from itertools import groupby
import json
from pathlib import Path

import bs4
import pdfplumber

from .tables import quarterly_rows
from .verify_sources import load_documents, verify_documents

HTML_TAGS = "h1,h2,h3,h4,h5,h6,p,li"
PDF_LINE_GAP = 6  # PDF points between consecutive lines
BULLETS = ("●", "•", "○")


def normalize(text: str) -> str:
    return " ".join(text.split())


def prose_blocks(lines, number):
    groups = []
    previous_bottom = 0
    previous_bold = False
    for line in lines:
        bold = all("bold" in c["fontname"].lower() for c in line["chars"])
        new_paragraph = line["top"] - previous_bottom > PDF_LINE_GAP
        bullet = line["text"].startswith(BULLETS)
        if not groups or bullet or new_paragraph or (previous_bold and not bold):
            groups.append([])
        groups[-1].append(line)
        previous_bottom = line["bottom"]
        previous_bold = bold

    for group in groups:
        text = normalize(" ".join(line["text"] for line in group))
        bbox = [
            min(line["x0"] for line in group), group[0]["top"],
            max(line["x1"] for line in group), group[-1]["bottom"],
        ]
        yield {
            "kind": "list_item" if text.startswith(BULLETS) else "paragraph",
            "text": text,
            "locator": {"page": number, "bbox": bbox},
        }


def page_blocks(page, doc):
    number = page.page_number
    cutoff = doc.get("footer_top", page.height)
    lines = [line for line in page.extract_text_lines() if line["top"] < cutoff]
    if number in doc.get("image_only_pages", []):
        if lines or not page.images:
            raise ValueError(f"Page {number} is not an image-only cover")
        return
    if not lines:
        raise ValueError(f"no text on page {number}")
    tables = [t for t in doc.get("tables", []) if t["page"] == number]

    def region(line):
        return next((i for i, t in enumerate(tables, 1)
                     if t["top"] <= line["top"] < t["bottom"]), None)

    seen = []
    for table, group in groupby(lines, key=region):
        if table is None:
            yield from prose_blocks(group, number)
        else:
            seen.append(table)
            yield from quarterly_rows(list(group), tables[table - 1], table)
    if seen != list(range(1, len(tables) + 1)):
        raise ValueError(f"Missing or unordered table on page {number}")


def pdf_blocks(path: Path, doc: dict):
    """Keep prose and table rows in physical page order."""
    with pdfplumber.open(path) as pdf:
        pages = doc["pages"]
        if not pages or pages != sorted(set(pages)):
            raise ValueError(f"{path}: expected ordered, unique page numbers")
        for number in pages:
            if not 1 <= number <= len(pdf.pages):
                raise ValueError(f"{path}: invalid page {number}")
            for index, block in enumerate(page_blocks(pdf.pages[number - 1], doc), 1):
                block["locator"]["page_block"] = index
                yield block


def html_blocks(path: Path, doc: dict):
    """Preserve element positions in the original article, before filtering."""
    soup = bs4.BeautifulSoup(path.read_bytes(), "html.parser")
    article = soup.select_one(doc["selector"])
    if article is None:
        raise ValueError(f"{path}: article not found")
    selector = doc.get("content_selector")
    headings = {}
    body_chars = 0
    tags = article.select(HTML_TAGS)
    for position, tag in enumerate(tags, 1):
        if selector and not tag.css.match(selector):
            continue
        if tag.find_parent(["nav", "aside", "footer", "form", "button", "figure"]):
            continue
        if tag.has_attr("hidden") or tag.find_parent(hidden=True):
            continue
        if tag.name == "p" and tag.find_parent("li"):
            continue
        # Nested lists have their own items. Avoid counting them in the parent.
        for extra in tag.select("ol, ul, button, script, style, [hidden]"):
            extra.extract()
        for br in tag.select("br"):
            br.replace_with(" ")
        text = normalize(tag.get_text())
        if not text:
            continue
        level = int(tag.name[1]) if tag.name.startswith("h") else None
        if tag.name == "p" and tag.strong and normalize(tag.strong.get_text()) == text:
            level = 2
        if level:
            headings = {n: title for n, title in headings.items() if n < level}
            headings[level] = text
            kind = "heading"
        else:
            kind = "list_item" if tag.name == "li" else "paragraph"
            body_chars += len(text)
        yield {
            "kind": kind,
            "text": text,
            "headings": list(headings.values()),
            "locator": {"element": position, "tag": tag.name, "anchor": tag.get("id")},
        }
    if body_chars < doc.get("min_body_chars", 1):
        raise ValueError(f"{path}: missing or short article body ({body_chars} characters)")


def ingest(manifest: Path, *, expanded: bool = False) -> Path:
    documents = load_documents(manifest, expanded=expanded)
    raw = manifest.parent / "raw"
    if not verify_documents(documents, raw):
        raise ValueError("Source verification failed")
    if len({doc["id"] for doc in documents}) != len(documents):
        raise ValueError("Duplicate document IDs")

    parsers = {"pdf": pdf_blocks, "html": html_blocks}
    records = []
    for doc in documents:
        parser = parsers[doc["format"]]
        for order, block in enumerate(parser(raw / doc["filename"], doc), 1):
            locator = block["locator"]
            if "page" in locator:
                key = f"p{locator['page']}-b{locator['page_block']}"
            else:
                key = f"e{locator['element']}"
            record = {
                "document_id": doc["id"],
                "block_id": f"{doc['id']}:{key}",
                "order": order,
                "text_sha256": hashlib.sha256(block["text"].encode()).hexdigest(),
                **block,
            }
            records.append(json.dumps(record, ensure_ascii=False, sort_keys=True))

    folder = manifest.parent / "processed"
    output = (folder / "expanded" if expanded else folder) / "blocks.jsonl"
    output.parent.mkdir(exist_ok=True, parents=True)
    payload = ("\n".join(records) + "\n").encode()
    temp = output.with_suffix(".tmp")
    temp.write_bytes(payload)
    temp.replace(output)
    digest = hashlib.sha256(payload).hexdigest()
    metadata = {
        "block_count": len(records),
        "blocks_sha256": digest,
        "documents": documents,
        "pdfplumber": pdfplumber.__version__,
        "beautifulsoup4": bs4.__version__,
        "pdf_line_gap": PDF_LINE_GAP,
    }
    output.with_suffix(".meta.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"{len(records)} blocks in {output} (SHA-256 {digest})")
    return output


if __name__ == "__main__":
    ingest(Path("data/manifest.json"))
