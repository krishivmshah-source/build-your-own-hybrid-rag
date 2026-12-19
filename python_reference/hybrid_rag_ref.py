"""Zero-dependency Python reference companion for Build Your Own Hybrid Local RAG Engine.

Mirrors the 5-chapter Rust engine in ~140 lines of pure Python stdlib so learners can
prototype in Python before studying the cache-conscious Rust implementation.
"""
from __future__ import annotations

import hashlib
import math
import re
import unittest
from dataclasses import dataclass


@dataclass(frozen=True)
class PyChunk:
    chunk_id: str
    doc_id: str
    text: str


def tokenize(text: str) -> list[str]:
    expanded = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [t for t in re.findall(r"[a-z0-9]{2,}", expanded.lower())]


def embed_hashed(text: str, dim: int = 128) -> list[float]:
    vec = [0.0] * dim
    toks = tokenize(text)
    for i, tok in enumerate(toks):
        feats = [(tok, 2.0)]
        if i + 1 < len(toks):
            feats.append((f"{tok}_{toks[i + 1]}", 1.4))
        for feat, w in feats:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % dim
            sign = 1.0 if (val >> 63) == 0 else -1.0
            vec[idx] += sign * w
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class MinimalHybridRag:
    def __init__(self, chunks: list[PyChunk], dim: int = 128, k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks = {c.chunk_id: c for c in chunks}
        self.dim = dim
        self.k1 = k1
        self.b = b
        self.vectors = {c.chunk_id: embed_hashed(c.text, dim) for c in chunks}
        self.doc_tokens = {c.chunk_id: tokenize(c.text) for c in chunks}
        self.avg_dl = (
            sum(len(t) for t in self.doc_tokens.values()) / max(len(chunks), 1)
        ) or 1.0
        self.df: dict[str, int] = {}
        for toks in self.doc_tokens.values():
            for uniq in set(toks):
                self.df[uniq] = self.df.get(uniq, 0) + 1

    def bm25_search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_terms = set(tokenize(query))
        n_docs = len(self.chunks)
        scored: list[tuple[str, float]] = []
        for cid, toks in self.doc_tokens.items():
            dl = max(len(toks), 1)
            score = 0.0
            for term in q_terms:
                df = self.df.get(term, 0)
                if df == 0:
                    continue
                tf = toks.count(term)
                if tf == 0:
                    continue
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * ((tf * (self.k1 + 1.0)) / (tf + norm) + 0.5)
            if score > 0:
                scored.append((cid, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def dense_search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        qv = embed_hashed(query, self.dim)
        scored = [(cid, cosine_sim(qv, vec)) for cid, vec in self.vectors.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def query_rrf(self, query: str, top_k: int = 3, rrf_k: float = 60.0) -> list[tuple[PyChunk, float]]:
        lex = self.bm25_search(query, top_k=top_k * 4)
        den = self.dense_search(query, top_k=top_k * 4)
        fused: dict[str, float] = {}
        for rank, (cid, _) in enumerate(lex, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, (cid, _) in enumerate(den, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.chunks[cid], s) for cid, s in ordered]


class TestPythonCompanion(unittest.TestCase):
    def test_hybrid_rrf_retrieval(self) -> None:
        rag = MinimalHybridRag(
            [
                PyChunk("c1", "wal.rs", "WriteAheadLog fdatasync group commit IEEE CRC32 frame"),
                PyChunk("c2", "hnsw.rs", "Hierarchical Navigable Small World multi-layer beam graph"),
                PyChunk("c3", "quant.rs", "Int4 asymmetric block quantization SIMD dot product"),
            ]
        )
        top = rag.query_rrf("CRC32 group commit durability", top_k=2)
        self.assertEqual(top[0][0].chunk_id, "c1")


if __name__ == "__main__":
    unittest.main()
