"""Fixed WordPiece windows with character ranges into the original blocks."""

import hashlib
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TOKENIZER_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
TOKENIZER_PATH = Path(".cache/tokenizers/minilm.json")


def load_tokenizer(path: Path = TOKENIZER_PATH, *, download: bool = False) -> Tokenizer:
    if not path.exists() and not download:
        raise FileNotFoundError("Run 'python -m ragbench.cli prepare' to cache the tokenizer")
    if download:
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/tokenizer.json"
        with urlopen(url, timeout=30) as response:
            payload = response.read()
    else:
        payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("MiniLM tokenizer checksum mismatch")
    tokenizer = Tokenizer.from_str(payload.decode("utf-8"))
    # The downloaded configuration pads and truncates to 128, even on long pages.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if download:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return tokenizer


@dataclass(frozen=True)
class SourceRange:
    block_id: str
    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    tokens: int
    ranges: tuple[SourceRange, ...]


def table_chunks(rows, tokenizer, size):
    """Pack whole, self-contained rows. Never separate a value from its header."""
    parts, ranges = [], []
    count = 0
    for row in rows:
        text = row["text"]
        tokens = len(tokenizer.encode(text, add_special_tokens=False).ids)
        if tokens > size:
            raise ValueError(f"{row['block_id']}: table row exceeds the window")
        if count + tokens > size:
            yield Chunk(f"{ranges[0].block_id}:w{size}", "\n".join(parts), count, tuple(ranges))
            parts, ranges, count = [], [], 0
        parts.append(text)
        ranges.append(SourceRange(row["block_id"], 0, len(text)))
        count += tokens
    if parts:
        yield Chunk(f"{ranges[0].block_id}:w{size}", "\n".join(parts), count, tuple(ranges))


def fixed_windows(blocks, tokenizer: Tokenizer, size: int, overlap: int) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than the window")
    if size + tokenizer.num_special_tokens_to_add(False) > 256:
        raise ValueError("Window exceeds the MiniLM encoder limit")

    def section(block):
        loc = block["locator"]
        return block["document_id"], loc.get("page"), loc.get("table")

    chunks = []
    for (doc, page, table), group in groupby(blocks, key=section):
        if table is not None:
            chunks.extend(table_chunks(group, tokenizer, size))
            continue
        # Join once per page. Repeated phrases must retain their own positions.
        parts, positions = [], []
        cursor = 0
        for block in group:
            if not parts:
                # A table can divide one page into multiple prose sections.
                first = block["locator"].get("page_block", 1)
                prefix = f"{doc}:p{page or 0}" + (f":b{first}" if first > 1 else "")
            parts.append(block["text"])
            end = cursor + len(block["text"])
            positions.append((block["block_id"], cursor, end))
            cursor = end + 1  # newline
        text = "\n".join(parts)
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
        start = 0
        while start < len(offsets):
            stop = min(start + size, len(offsets))
            left = offsets[start][0]
            # A WordPiece continuation at the start can tokenize differently alone.
            # Recount the exact saved text and shorten the end if it exceeds the cap.
            while stop > start:
                right = offsets[stop - 1][1]
                count = len(tokenizer.encode(text[left:right], add_special_tokens=False).ids)
                if count <= size:
                    break
                stop -= 1
            if stop == start or (stop < len(offsets) and stop - start <= overlap):
                raise ValueError(f"{prefix}: cannot fit a window with the requested overlap")
            ranges = tuple(
                SourceRange(key, max(left, a) - a, min(right, b) - a)
                for key, a, b in positions if a < right and b > left
            )
            key = f"{prefix}:w{size}:o{overlap}:t{start:06d}"
            chunks.append(Chunk(key, text[left:right], count, ranges))
            if stop == len(offsets):
                break
            start = stop - overlap
    return chunks
