"""Check the small, fictional documents used for offline tests."""

from pathlib import Path

import pdfplumber
from bs4 import BeautifulSoup

FIXTURES = Path(__file__).parent / "fixtures"


def test_dispatch_guide_distinguishes_delivery_windows():
    html = (FIXTURES / "dispatch.html").read_text(encoding="utf-8")
    article = BeautifulSoup(html, "html.parser").find("article")
    assert article is not None
    text = article.get_text(" ", strip=True)
    assert "Harbor depot serves the east district" in text
    assert "standard orders, the promised delivery window is 30 minutes" in text
    assert "express orders, the promised delivery window is 20 minutes" in text
    assert "Archive" not in text


def test_report_preserves_depot_and_quarter_columns():
    with pdfplumber.open(FIXTURES / "deliveries.pdf") as report:
        assert len(report.pages) == 1
        assert report.pages[0].extract_table() == [
            ["Depot", "Q1", "Q2"],
            ["Harbor", "1,204", "1,240"],
            ["Hill", "1,240", "1,204"],
        ]
