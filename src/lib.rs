pub mod bm25;
pub mod chunker;
pub mod hnsw;
pub mod hybrid;

#[cfg(test)]
mod tests {
    use crate::bm25::{decode_varints, encode_varints, tokenize_code_aware, Bm25Index, Bm25Params};
    use crate::chunker::{chunk_document, ChunkerConfig};
    use crate::hnsw::{HnswConfig, HnswIndex};
    use crate::hybrid::HybridRagEngine;

    #[test]
    fn test_varint_roundtrip() {
        let nums = vec![0, 1, 127, 128, 255, 16_384, 1_048_575, u32::MAX];
        let encoded = encode_varints(&nums);
        assert!(encoded.len() < nums.len() * 4);
        assert_eq!(decode_varints(&encoded), nums);
    }

    #[test]
    fn test_code_identifier_tokenization() {
        let toks = tokenize_code_aware("fn searchLayerHnsw(ef_construction: usize)");
        assert!(toks.contains(&"search".to_string()));
        assert!(toks.contains(&"layer".to_string()));
        assert!(toks.contains(&"hnsw".to_string()));
        assert!(toks.contains(&"ef".to_string()));
        assert!(toks.contains(&"construction".to_string()));
    }

    #[test]
    fn test_syntactic_chunker_respects_boundaries() {
        let rust_code = "\
pub struct RaftState {
    pub term: u64,
    pub voted_for: Option<u64>,
    pub commit_index: u64,
}

pub fn append_entries(term: u64, leader_id: u64, prev_log_idx: u64) -> bool {
    if term == 0 {
        return false;
    }
    leader_id > 0 && prev_log_idx >= 0
}
";
        let cfg = ChunkerConfig {
            target_tokens: 18,
            max_tokens: 60,
            overlap_lines: 1,
        };
        let chunks = chunk_document("raft.rs", rust_code, &cfg);
        assert!(chunks.len() >= 2);
        assert!(chunks[0].text.contains("struct RaftState"));
        assert!(chunks.last().unwrap().text.contains("fn append_entries"));
    }

    #[test]
    fn test_bm25_exact_symbol_ranking() {
        let docs = vec![
            (1, "HNSW navigable small world graph approximate nearest neighbor vector search"),
            (2, "Write-ahead log fsync CRC32checksum group commit durability B-Tree page"),
            (3, "Reciprocal rank fusion combines sparse BM25 lexical and dense vector rankings"),
        ];
        let idx = Bm25Index::build(&docs, Bm25Params::default());
        let hits = idx.search("CRC32checksum fsync durability", 2);
        assert_eq!(hits[0].0, 2);
    }

    #[test]
    fn test_hnsw_high_recall_against_bruteforce() {
        let dim = 32;
        let mut hnsw = HnswIndex::new(
            dim,
            HnswConfig {
                m: 12,
                m_max0: 24,
                ef_construction: 64,
                ef_search: 48,
                seed: 42,
            },
        );

        let mut state = 123456789u64;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        };

        for id in 0..300u64 {
            let v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            hnsw.insert(id, v);
        }

        let mut matched = 0usize;
        let queries = 25usize;
        let k = 10usize;
        for _ in 0..queries {
            let q: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
            let approx = hnsw.search(&q, k);
            let exact = hnsw.exact_brute_force(&q, k);
            for (eid, _) in &exact {
                if approx.iter().any(|(aid, _)| aid == eid) {
                    matched += 1;
                }
            }
        }
        let recall = matched as f32 / (queries * k) as f32;
        assert!(recall >= 0.90, "expected Recall@10 >= 0.90, got {}", recall);
    }

    #[test]
    fn test_hybrid_engine_and_crc32_snapshot() {
        let corpus = vec![
            (
                "storage/wal.rs",
                "pub fn flush_wal_segment(fd: i32) {\n    // Group commit fsync barrier with IEEE CRC32 frame header\n}\n",
            ),
            (
                "index/hnsw.rs",
                "pub fn search_hnsw_layer(ef_search: usize) {\n    // Multi-layer navigable small world greedy beam traversal\n}\n",
            ),
            (
                "fusion/rrf.rs",
                "pub fn reciprocal_rank_fusion(k: f32) {\n    // Combines sparse BM25+ lexical postings and dense embeddings\n}\n",
            ),
        ];

        let engine = HybridRagEngine::build_from_documents(&corpus, 128);
        let hits = engine.query("CRC32 fsync group commit", 2, 0.75);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].doc_id, "storage/wal.rs");

        let mut snap = engine.serialize_corpus_snapshot();
        let (dim, count) = HybridRagEngine::verify_snapshot(&snap).unwrap();
        assert_eq!(dim, 128);
        assert_eq!(count, engine.chunk_count());

        // Flip 1 bit to verify CRC32 corruption detection.
        snap[20] ^= 0x01;
        assert!(HybridRagEngine::verify_snapshot(&snap).is_err());
    }
}
