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


def fixed_windows(blocks, tokenizer: Tokenizer, size: int, overlap: int) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than the window")
    if size + tokenizer.num_special_tokens_to_add(False) > 256:
        raise ValueError("Window exceeds the MiniLM encoder limit")

    def section(block):
        return block["document_id"], block["locator"].get("page")

    chunks = []
    for (doc, page), group in groupby(blocks, key=section):
        # Join once per page. Repeated phrases must retain their own positions.
        parts, positions = [], []
        cursor = 0
        for block in group:
            parts.append(block["text"])
            end = cursor + len(block["text"])
            positions.append((block["block_id"], cursor, end))
            cursor = end + 1  # newline
        text = "\n".join(parts)
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
        for start in range(0, len(offsets), size - overlap):
            stop = min(start + size, len(offsets))
            left, right = offsets[start][0], offsets[stop - 1][1]
            ranges = tuple(
                SourceRange(key, max(left, a) - a, min(right, b) - a)
                for key, a, b in positions if a < right and b > left
            )
            key = f"{doc}:p{page or 0}:w{size}:o{overlap}:t{start:06d}"
            chunks.append(Chunk(key, text[left:right], stop - start, ranges))
            if stop == len(offsets):
                break
    return chunks
