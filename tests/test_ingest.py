import hashlib
import json
from pathlib import Path

import pdfplumber
import pytest
from bs4 import BeautifulSoup

from ragbench.ingest import html_blocks, ingest, normalize, pdf_blocks
from ragbench.tables import quarterly_rows

FIXTURES = Path(__file__).parent / "fixtures"


def test_quarterly_table_keeps_columns_and_prose_separate():
    table = dict(page=1, top=180, bottom=280, section="Deliveries", rows=2, label_heading="Depot")
    path = FIXTURES / "deliveries.pdf"
    blocks = list(pdf_blocks(path, {"pages": [1], "tables": [table]}))
    rows = [b for b in blocks if b["kind"] == "table_row"]
    assert [r["label"] for r in rows] == ["Harbor", "Hill"]
    assert rows[0]["text"] == "Deliveries | Harbor | Q1 1,204 | Q2 1,240"
    assert rows[1]["text"] == "Deliveries | Hill | Q1 1,240 | Q2 1,204"
    assert not any("1,240" in b["text"] for b in blocks if b["kind"] != "table_row")
    tops = [b["locator"]["bbox"][1] for b in blocks]
    assert tops == sorted(tops)
    with pdfplumber.open(path) as pdf:
        for r in rows:
            for cell in r["cells"]:
                assert pdf.pages[0].crop(cell["bbox"]).extract_text() == cell["value"]
    with pytest.raises(ValueError, match="row count"):
        list(pdf_blocks(path, {"pages": [1], "tables": [table | {"bottom": 250}]}))


def test_financial_table_signs_units_and_alignment(monkeypatch):
    def line(y, label, values):
        words = []
        for x, text in enumerate([label, *values]):
            if text:
                words.append(dict(text=text, x0=x*50, x1=x*50+40, top=y, bottom=y+10))
        return dict(chars=words, text=" ".join(w["text"] for w in words),
                    x0=0, x1=140, top=y, bottom=y+10)

    monkeypatch.setattr(pdfplumber.utils, "extract_words", lambda words: words)
    lines = [
        line(0, "", ["Q4FY25", "Q1FY26"]),
        line(20, "Revenue (INR Cr)", ["1,234", "-567"]),
        line(40, "YoY %", ["-3.4%", "0.0%"]),
    ]
    spec = {"section": "Example", "rows": 2, "page": 5}
    revenue, change = quarterly_rows(lines, spec, 1)
    assert revenue["unit"] == "INR Cr"
    assert revenue["cells"][1]["value"] == "-567"
    assert change["unit"] == "%"
    assert "Revenue (INR Cr) / YoY % | Q4FY25 -3.4%" in change["text"]
    lines[1]["chars"][2]["x0"] = 0
    with pytest.raises(ValueError, match="invalid value"):
        list(quarterly_rows(lines, spec, 1))


def test_expansion_preserves_pilot(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    documents = []
    for key in ("first", "second"):
        content = f"<article><p>{key}</p></article>".encode()
        (raw / key).write_bytes(content)
        documents.append({"id": key, "filename": key, "format": "html", "selector": "article",
                          "sha256": hashlib.sha256(content).hexdigest()})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"pilot_ids": ["first"], "documents": documents}))
    pilot = ingest(manifest)
    original = pilot.read_bytes()
    expanded = ingest(manifest, expanded=True)
    assert [json.loads(line)["document_id"] for line in expanded.read_bytes().splitlines()] == [
        "first", "second"
    ]
    assert pilot.read_bytes() == original
    assert json.loads(original)["document_id"] == "first"


def test_pdf_blocks_follow_page_order_and_resolve_to_text():
    path = FIXTURES / "deliveries.pdf"
    blocks = list(pdf_blocks(path, {"pages": [1]}))
    assert blocks
    with pdfplumber.open(path) as pdf:
        top = 0
        for block in blocks:
            loc = block["locator"]
            assert loc["page"] == 1
            assert loc["bbox"][1] >= top
            top = loc["bbox"][1]
            region = pdf.pages[loc["page"] - 1].crop(loc["bbox"])
            assert normalize(region.extract_text()) == block["text"]
    assert any("Harbor" in b["text"] and "1,240" in b["text"] for b in blocks)


@pytest.mark.parametrize("pages", [[], [0], [2], [1, 1]])
def test_pdf_rejects_invalid_pages(pages):
    with pytest.raises(ValueError, match="page"):
        list(pdf_blocks(FIXTURES / "deliveries.pdf", {"pages": pages}))


def test_pdf_rejects_empty_region():
    with pytest.raises(ValueError, match="no text"):
        list(pdf_blocks(FIXTURES / "deliveries.pdf", {"pages": [1], "footer_top": 0}))


def test_html_preserves_source_positions_without_promotion_or_comments(tmp_path):
    path = tmp_path / "post.html"
    path.write_text(
        """<article>
        <nav><p data-body>Menu</p></nav>
        <h1 data-body>Dispatch</h1><p>Sign up!</p>
        <p data-body><strong>Times</strong></p>
        <p data-body id="eta">Allow <em>20</em> minutes.<button>Share</button></p>
        <aside><p data-body>Comments</p></aside>
        <ul><li data-body>Standard</li><li data-body>Express</li></ul>
        </article>""",
        encoding="utf-8",
    )
    blocks = list(html_blocks(path, {"selector": "article", "content_selector": "[data-body]"}))
    assert [b["text"] for b in blocks] == [
        "Dispatch", "Times", "Allow 20 minutes.", "Standard", "Express"
    ]
    assert blocks[2]["locator"] == {"element": 5, "tag": "p", "anchor": "eta"}
    assert blocks[2]["headings"] == ["Dispatch", "Times"]
    assert blocks[4]["kind"] == "list_item"


@pytest.mark.parametrize("html", [
    "<nav>Login</nav>",
    "<article><h1>Title only</h1></article>",
    "<article><p>  </p></article>",
    "<article><p>Sign in</p></article>",
])
def test_html_rejects_missing_or_short_body(tmp_path, html):
    path = tmp_path / "empty.html"
    path.write_text(html, encoding="utf-8")
    with pytest.raises(ValueError, match="article"):
        list(html_blocks(path, {"selector": "article", "min_body_chars": 20}))


def test_offline_ingestion_is_reproducible_and_preserves_last_good_run(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    docs = []
    for name, scope in [("deliveries.pdf", {"pages": [1]}), ("dispatch.html", {"selector": "article"})]:
        data = (FIXTURES / name).read_bytes()
        (raw / name).write_bytes(data)
        docs.append({
            "id": Path(name).stem,
            "filename": name,
            "format": Path(name).suffix[1:],
            "sha256": hashlib.sha256(data).hexdigest(),
            **scope,
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": docs}), encoding="utf-8")
    output = ingest(manifest)
    first = output.read_bytes()
    assert ingest(manifest).read_bytes() == first
    meta = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["blocks_sha256"] == hashlib.sha256(first).hexdigest()
    blocks = [json.loads(line) for line in first.splitlines()]
    assert len({b["block_id"] for b in blocks}) == len(blocks) == meta["block_count"]
    article = BeautifulSoup((raw / "dispatch.html").read_bytes(), "html.parser").article
    tags = article.select("h1,h2,p")
    assert [b["document_id"] for b in blocks if b["order"] == 1] == ["deliveries", "dispatch"]
    for block in blocks:
        assert block["text_sha256"] == hashlib.sha256(block["text"].encode()).hexdigest()
        if block["document_id"] == "dispatch":
            tag = tags[block["locator"]["element"] - 1]
            assert tag.get_text() == block["text"]

    (raw / "dispatch.html").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="verification failed"):
        ingest(manifest)
    assert output.read_bytes() == first
