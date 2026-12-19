use std::time::Instant;
use hybrid_rag_from_scratch::hnsw::{HnswConfig, HnswIndex};
use hybrid_rag_from_scratch::hybrid::HybridRagEngine;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("demo");

    match mode {
        "bench" => run_benchmarks(),
        _ => run_interactive_demo(args.get(2).map(|s| s.as_str())),
    }
}

fn sample_systems_corpus() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "src/storage/wal.rs",
            "pub struct WriteAheadLog {\n    fd: i32,\n    lsn: u64,\n}\n\npub fn append_frame_crc32(payload: &[u8]) -> u64 {\n    // Appends length-prefixed record guarded by IEEE 802.3 CRC32 and batches fdatasync group commits.\n    payload.len() as u64\n}",
        ),
        (
            "src/index/hnsw.rs",
            "pub fn select_neighbors_heuristic(m_max: usize) {\n    // Malkov & Yashunin Algorithm 4 diversity pruning prevents hub-node collapse in skewed vector manifolds.\n}",
        ),
        (
            "src/index/bm25_wand.rs",
            "pub fn wand_maxscore_query(k1: f32, b: f32) {\n    // Varint LEB128 delta-compressed postings lists with upper-bound MaxScore candidate skipping.\n}",
        ),
        (
            "src/quant/int4_gemv.rs",
            "pub fn q4_awq_matvec(scales: &[f32], packed: &[u8]) {\n    // Group-32 asymmetric 4-bit dequantization fused with 8-lane SIMD dot-product accumulators.\n}",
        ),
        (
            "src/consensus/mvcc_cas.rs",
            "pub fn optimistic_etag_commit(expected_rev: &str) {\n    // Multi-version concurrency control using HTTP If-None-Match ETag validation and 3-way CRDT merge.\n}",
        ),
        (
            "src/net/dns_fountain.rs",
            "pub fn decode_xor_parity_shards(blocks: &[Vec<u8>]) {\n    // Reconstructs dropped UDP DNS TXT dead-drop chunks using XOR erasure coding and HKDF-SHA256.\n}",
        ),
    ]
}

fn run_interactive_demo(custom_query: Option<&str>) {
    let corpus = sample_systems_corpus();
    let t0 = Instant::now();
    let engine = HybridRagEngine::build_from_documents(&corpus, 256);
    let build_us = t0.elapsed().as_micros();
    let snap = engine.serialize_corpus_snapshot();

    println!("=== Build Your Own Hybrid Local RAG Engine (Zero-Framework Rust) ===");
    println!(
        "Indexed {} syntactic chunks | Varint BM25 postings: {} B | CRC32 snapshot: {} B | Build: {} us\n",
        engine.chunk_count(),
        engine.bm25_bytes(),
        snap.len(),
        build_us
    );

    let queries = if let Some(q) = custom_query {
        vec![q]
    } else {
        vec![
            "fdatasync group commit CRC32 durability",
            "prevent hub collapse in vector graph neighbors",
            "4-bit SIMD matrix vector dequantization",
        ]
    };

    for q in queries {
        let qt = Instant::now();
        let hits = engine.query(q, 3, 0.75);
        let q_us = qt.elapsed().as_micros();
        println!("Query: \"{}\" ({} us)", q, q_us);
        for (i, h) in hits.iter().enumerate() {
            println!(
                "  #{:<2} [RRF={:.5} | BM25={:?} | HNSW={:?}] {}:{}-{}",
                i + 1,
                h.rrf_score,
                h.lexical_rank,
                h.dense_rank,
                h.doc_id,
                h.start_line,
                h.end_line
            );
            println!("      {}", h.snippet);
        }
        println!();
    }
}

fn run_benchmarks() {
    println!("=== Hybrid RAG Reproducible Benchmark Suite ===");
    let n_vectors = 2_000usize;
    let dim = 64usize;
    let n_queries = 100usize;
    let top_k = 10usize;

    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    };

    let mut hnsw = HnswIndex::new(
        dim,
        HnswConfig {
            m: 14,
            m_max0: 28,
            ef_construction: 80,
            ef_search: 64,
            seed: 7,
        },
    );

    let t_build = Instant::now();
    for id in 0..n_vectors as u64 {
        let v: Vec<f32> = (0..dim).map(|_| next_f32()).collect();
        hnsw.insert(id, v);
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let queries: Vec<Vec<f32>> = (0..n_queries)
        .map(|_| (0..dim).map(|_| next_f32()).collect())
        .collect();

    let t_hnsw = Instant::now();
    let approx_results: Vec<Vec<(u64, f32)>> =
        queries.iter().map(|q| hnsw.search(q, top_k)).collect();
    let hnsw_us_per_q = (t_hnsw.elapsed().as_secs_f64() * 1e6) / n_queries as f64;

    let t_bf = Instant::now();
    let exact_results: Vec<Vec<(u64, f32)>> = queries
        .iter()
        .map(|q| hnsw.exact_brute_force(q, top_k))
        .collect();
    let bf_us_per_q = (t_bf.elapsed().as_secs_f64() * 1e6) / n_queries as f64;

    let mut hits = 0usize;
    for (approx, exact) in approx_results.iter().zip(exact_results.iter()) {
        for (eid, _) in exact {
            if approx.iter().any(|(aid, _)| aid == eid) {
                hits += 1;
            }
        }
    }
    let recall = (hits as f64) / ((n_queries * top_k) as f64);

    println!("Vectors: {} x {}D | Max HNSW Layer: {}", n_vectors, dim, hnsw.max_level());
    println!("Index Build Time : {:.2} ms", build_ms);
    println!("HNSW Query p50   : {:.1} us/query ({:.0} QPS)", hnsw_us_per_q, 1e6 / hnsw_us_per_q);
    println!("Exact Scan p50   : {:.1} us/query (Speedup: {:.2}x)", bf_us_per_q, bf_us_per_q / hnsw_us_per_q);
    println!("Measured Recall@{}: {:.2}%", top_k, recall * 100.0);
}
