"""Read reviewed, single-line quarterly tables from the shareholder letter."""

import re

import pdfplumber


def bbox(item):
    return [item[key] for key in ("x0", "top", "x1", "bottom")]


def quarterly_rows(lines, region, table_number):
    """Read in column order and reject missing or shifted values instead of guessing."""
    where = f"page {region['page']}, table {table_number}"
    if len(lines) != region["rows"] + 1:
        raise ValueError(f"{where}: unexpected row count")
    header = pdfplumber.utils.extract_words(lines[0]["chars"])
    if header and header[0]["text"] == region.get("label_heading"):
        header = header[1:]
    periods = [word["text"] for word in header]
    if (len(set(periods)) != len(periods) or len(periods) < 2
            or not all(re.fullmatch(r"Q[1-4](?:FY\d{2})?", p) for p in periods)):
        raise ValueError(f"{where}: invalid quarter headings")

    parent = None
    for index, line in enumerate(lines[1:], 1):
        words = pdfplumber.utils.extract_words(line["chars"])
        columns = words[-len(periods):]
        fields = line["text"].rsplit(maxsplit=len(periods))
        if len(fields) != len(periods) + 1 or len(words) <= len(periods):
            raise ValueError(f"{where}, row {index}: missing label or cells")
        label, *values = fields
        cells = []
        for heading, word, value in zip(header, columns, values, strict=True):
            center = (word["x0"] + word["x1"]) / 2
            if (not heading["x0"] <= center <= heading["x1"]
                    or word["text"] != value
                    or not re.fullmatch(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?", value)):
                raise ValueError(f"{where}, row {index}: invalid value under {heading['text']}")
            cells.append({"period": heading["text"], "value": value, "bbox": bbox(word)})

        # Growth subrows inherit the measure, but their own unit is percent.
        if label.startswith("Growth -") or label == "YoY %":
            if not parent:
                raise ValueError(f"{where}: growth row without a parent measure")
            measure = f"{parent} / {label}"
        else:
            parent = label
            measure = label
        suffix = re.search(r"\(([^()]+)\)$", label)
        unit = "%" if values[0].endswith("%") else (
            suffix.group(1) if suffix and suffix.group(1) != "Exit" else "count"
        )
        pairs = [f"{cell['period']} {cell['value']}" for cell in cells]
        yield {
            "kind": "table_row",
            "text": " | ".join([region["section"], measure, *pairs]),
            "section": region["section"],
            "label": label,
            "unit": unit,
            "cells": cells,
            "locator": {
                "page": region["page"], "table": table_number, "row": index,
                "bbox": bbox(line), "header_bbox": bbox(lines[0]),
            },
        }
