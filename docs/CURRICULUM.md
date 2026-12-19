# Implementation Notes

Notes on the five modules in `src/` for `build-your-own-hybrid-rag`.

## 1. Syntactic chunking (`src/chunker.rs`)

Fixed-size character slices frequently split function signatures from their bodies or cut across fenced Markdown blocks. `chunk_document` scans line by line, tracks code fences, and treats zero-indent declarations (`fn`, `pub fn`, `struct`, `enum`, `impl`, `trait`, `def`, `class`, `func`) and Markdown headings as preferred split boundaries once a chunk reaches at least half of `target_tokens` (96). When a single block exceeds `max_tokens` (160), it falls back to a 2-line overlap. Each chunk ID is a 64-bit FNV-1a hash over `(doc_id, start_line, body)`.

## 2. BM25+ with varint postings and MaxScore (`src/bm25.rs`)

Standard BM25 can over-penalize long files where a query term appears once. `Bm25Index` uses BM25+ (`k1 = 1.2`, `b = 0.75`, `delta = 0.5`):

```text
idf(q)   = ln((N - df(q) + 0.5) / (df(q) + 0.5) + 1)
score(D) = sum_q idf(q) * ( (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |D| / avgdl)) + delta )
```

- `tokenize_code_aware` splits `camelCase` and `snake_case` identifiers so queries match sub-tokens.
- Sorted `(doc_id, tf)` pairs are delta-encoded and packed with 7-bit LEB128 varints (`encode_varints`).
- Each term stores its maximum single-document score (`max_term_score`). At query time, terms are evaluated from highest upper bound to lowest, skipping cold documents whose remaining upper-bound sum cannot beat the current top-k threshold.

## 3. Multi-layer HNSW (`src/hnsw.rs`)

Follows Malkov & Yashunin (TPAMI 2018):
- Node maximum layer is sampled via `floor(-ln(U) / ln(M))` using a deterministic SplitMix64 generator.
- Search runs greedy 1-nearest-neighbor descent from `max_level` down to layer 1, then a bounded beam search (`ef_search`) on layer 0 using a min-heap candidate frontier and max-heap result set.
- Neighbor pruning implements Algorithm 4 (`select_neighbors_heuristic`): candidate `c` is deferred if it is closer to an already-chosen neighbor `s` than to the base vector, preserving cross-cluster edges.
- Vectors are L2-normalized on insert so cosine distance reduces to `1.0 - dot(a, b)` unrolled across four accumulator pairs.

## 4. Rank fusion and diversification (`src/hybrid.rs`)

BM25+ scores and cosine similarities have different scales, so `reciprocal_rank_fusion` merges rank positions directly:

```text
RRF(d) = w_lex / (60 + rank_bm25(d)) + w_dense / (60 + rank_hnsw(d))
```

`mmr_diversify` then applies Maximal Marginal Relevance (`lambda = 0.75`) to suppress near-duplicate chunks from adjacent lines of the same file.

## 5. Binary snapshots (`src/hybrid.rs`)

`serialize_corpus_snapshot` writes deterministic little-endian records prefixed by `HYBRAG01` and trailed by an IEEE 802.3 CRC32 (`0xEDB88320`) checksum verified on load.
