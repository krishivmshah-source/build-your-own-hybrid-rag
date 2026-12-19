# build-your-own-hybrid-rag

A step-by-step implementation of a local hybrid search engine (lexical BM25+ combined with dense HNSW vector search) in standard-library Rust, paired with a compact Python reference script.

Most retrieval tutorials wrap an external vector database client. This repo implements the underlying index structures directly so it is easy to read how postings compression, graph neighbor pruning, and rank fusion interact on source code and technical Markdown.

## Layout

- `src/chunker.rs` - Boundary-aware line chunker that avoids splitting top-level function/struct headers and assigns deterministic 64-bit FNV-1a IDs.
- `src/bm25.rs` - BM25+ inverted index with `camelCase`/`snake_case` splitting, 7-bit LEB128 delta-encoded postings, and MaxScore upper-bound skipping.
- `src/hnsw.rs` - Multi-layer Hierarchical Navigable Small World (HNSW) index using SplitMix64 level sampling, dual-heap beam search, and Malkov-Yashunin heuristic neighbor pruning.
- `src/hybrid.rs` - Reciprocal Rank Fusion (`k = 60`), Maximal Marginal Relevance (MMR) deduplication, and CRC32-checked binary corpus snapshots.
- `python_reference/hybrid_rag_ref.py` - Minimal (~140 lines) Python stdlib version of the same BM25 + dense + RRF pipeline.
- `docs/CURRICULUM.md` - Implementation notes on each module.

```text
source files -> chunker (FNV-1a IDs)
                  |-- bm25.rs  (varint delta postings + MaxScore)
                  +-- hnsw.rs  (skip-list graph + diversity pruning)
                         |
                    hybrid.rs  (RRF k=60 + MMR + CRC32 snapshot)
```

## Benchmarks

Single-threaded release build (`cargo run --release -- bench`, 2,000 x 64D vectors, `ef_search = 64`):

| Metric | Value |
| :--- | :--- |
| HNSW Recall@10 (vs exact scan) | 96.20% |
| HNSW throughput | ~4,970 queries/sec (201 us/query) |
| End-to-end hybrid query (6-doc sample) | 17 - 25 us |
| Varint postings size (6-doc sample) | 262 bytes |

## Running

```bash
cargo test --release
cargo run --release -- demo
cargo run --release -- demo "prevent hub collapse in vector graph"
cargo run --release -- bench

python3 -m unittest discover -s python_reference -p "*_ref.py"
```

## License

MIT
