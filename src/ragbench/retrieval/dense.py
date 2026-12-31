"""Local MiniLM encoding and exact cosine similarity search."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .. import chunking
from .lexical import Hit

DIMENSIONS = 384
MODEL_PATH = Path("models") / "all-MiniLM-L6-v2" / chunking.REVISION
FILES = {
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "config_sentence_transformers.json": "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3",
    "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
    "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
    "sentence_bert_config.json": "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "tokenizer.json": chunking.TOKENIZER_SHA256,
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def verify_model(folder: Path = MODEL_PATH, *, download: bool = False):
    """Download only on explicit setup. Verify every file before any model import."""
    verify_files(folder, chunking.MODEL, chunking.REVISION, FILES, download=download)


def verify_files(folder, model, revision, files, *, download=False):
    for name, expected in files.items():
        path = folder / name
        source = path
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing {name} for {model}. Run the matching --prepare command")
            url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            source = path.with_suffix(path.suffix + ".part")
            with urlopen(url, timeout=180) as response, source.open("wb") as out:
                while data := response.read(1024 * 1024):
                    out.write(data)
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Model checksum mismatch for {name}")
        if source != path:
            source.replace(path)


class MiniLM:
    def __init__(self):
        verify_model()
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        self.model = SentenceTransformer(str(MODEL_PATH.resolve()), device="cpu",
                                         local_files_only=True, trust_remote_code=False)
        self.model.eval()
        self.inference_mode = torch.inference_mode

    def encode(self, text: str) -> np.ndarray:
        # Batch size one, no implicit truncation. Include CLS and SEP in the length check.
        features = self.model.tokenizer(text, truncation=False, return_tensors="pt")
        length = features["input_ids"].shape[1]
        if length > self.model.max_seq_length:
            raise ValueError(f"MiniLM input exceeds the encoder limit ({length} tokens)")
        with self.inference_mode():
            vector = self.model(dict(features))["sentence_embedding"][0].numpy()
        if vector.shape != (DIMENSIONS,):
            raise ValueError("Unexpected embedding size")
        return vector


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Expected finite, nonzero embeddings")
    return vectors / norms


class DenseIndex:
    def __init__(self, ids: list[str], vectors: np.ndarray):
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected unique chunk IDs")
        if vectors.ndim != 2 or vectors.shape[0] != len(ids):
            raise ValueError("Need one vector per chunk")
        self.ids = tuple(ids)
        self.vectors = normalize(vectors)

    def search_vector(self, query: np.ndarray, limit: int = 20) -> list[Hit]:
        if query.shape != (self.vectors.shape[1],):
            raise ValueError("Query dimension mismatch")
        if limit <= 0:
            return []
        scores = self.vectors @ normalize(query)
        hits = [Hit(key, float(score)) for key, score in zip(self.ids, scores, strict=True)]
        return sorted(hits, key=lambda h: (-h.score, h.chunk_id))[:limit]
