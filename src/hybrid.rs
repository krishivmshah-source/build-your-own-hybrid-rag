//! Chapters 4 & 5: Reciprocal Rank Fusion (RRF), Maximal Marginal Relevance (MMR),
//! and CRC32-Verified Binary Snapshot Persistence.

use std::collections::HashMap;
use crate::bm25::{Bm25Index, Bm25Params};
use crate::chunker::{chunk_document, Chunk, ChunkerConfig};
use crate::hnsw::{cosine_distance_unit, embed_text_hashed, HnswConfig, HnswIndex};

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub chunk_id: u64,
    pub doc_id: String,
    pub start_line: usize,
    pub end_line: usize,
    pub rrf_score: f32,
    pub lexical_rank: Option<usize>,
    pub dense_rank: Option<usize>,
    pub snippet: String,
}

/// Computes Reciprocal Rank Fusion: `RRF(d) = sum_{r in rankings} weight_r / (k + rank_r(d))`
/// (Cormack, Clarke & Buettcher, SIGIR 2009, standard `k = 60.0`).
pub fn reciprocal_rank_fusion(
    lexical: &[(u64, f32)],
    dense: &[(u64, f32)],
    rrf_k: f32,
    lexical_weight: f32,
    dense_weight: f32,
) -> Vec<(u64, f32, Option<usize>, Option<usize>)> {
    let mut fused: HashMap<u64, (f32, Option<usize>, Option<usize>)> = HashMap::new();

    for (rank0, &(id, _)) in lexical.iter().enumerate() {
        let rank = rank0 + 1;
        let entry = fused.entry(id).or_insert((0.0, None, None));
        entry.0 += lexical_weight / (rrf_k + rank as f32);
        entry.1 = Some(rank);
    }

    for (rank0, &(id, _)) in dense.iter().enumerate() {
        let rank = rank0 + 1;
        let entry = fused.entry(id).or_insert((0.0, None, None));
        entry.0 += dense_weight / (rrf_k + rank as f32);
        entry.2 = Some(rank);
    }

    let mut ranked: Vec<(u64, f32, Option<usize>, Option<usize>)> = fused
        .into_iter()
        .map(|(id, (score, lr, dr))| (id, score, lr, dr))
        .collect();

    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked
}

/// Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998) diversity reranker.
/// `lambda = 1.0` gives pure relevance; `lambda = 0.7` penalizes near-duplicate chunks.
pub fn mmr_diversify(
    candidates: &[(u64, f32, Option<usize>, Option<usize>)],
    embeddings: &HashMap<u64, Vec<f32>>,
    lambda: f32,
    top_k: usize,
) -> Vec<(u64, f32, Option<usize>, Option<usize>)> {
    if candidates.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let max_rel = candidates
        .iter()
        .map(|c| c.1)
        .fold(1e-9f32, f32::max);

    let mut remaining = candidates.to_vec();
    let mut selected: Vec<(u64, f32, Option<usize>, Option<usize>)> = Vec::with_capacity(top_k);

    while !remaining.is_empty() && selected.len() < top_k {
        let mut best_pos = 0usize;
        let mut best_mmr = f32::NEG_INFINITY;

        for (idx, cand) in remaining.iter().enumerate() {
            let norm_rel = cand.1 / max_rel;
            let max_sim_to_selected = if selected.is_empty() {
                0.0
            } else if let Some(c_vec) = embeddings.get(&cand.0) {
                selected
                    .iter()
                    .filter_map(|sel| embeddings.get(&sel.0))
                    .map(|s_vec| 1.0 - cosine_distance_unit(c_vec, s_vec))
                    .fold(0.0f32, f32::max)
            } else {
                0.0
            };

            let mmr = lambda * norm_rel - (1.0 - lambda) * max_sim_to_selected;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_pos = idx;
            }
        }

        selected.push(remaining.remove(best_pos));
    }
    selected
}

/// IEEE 802.3 CRC32 checksum computed from first principles for binary snapshot verification.
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

pub struct HybridRagEngine {
    dim: usize,
    chunks: HashMap<u64, Chunk>,
    embeddings: HashMap<u64, Vec<f32>>,
    bm25: Bm25Index,
    hnsw: HnswIndex,
}

impl HybridRagEngine {
    pub fn build_from_documents(documents: &[(&str, &str)], dim: usize) -> Self {
        let chunk_cfg = ChunkerConfig::default();
        let mut all_chunks = Vec::new();
        for &(doc_id, body) in documents {
            all_chunks.extend(chunk_document(doc_id, body, &chunk_cfg));
        }

        let bm25_inputs: Vec<(u64, &str)> =
            all_chunks.iter().map(|c| (c.id, c.text.as_str())).collect();
        let bm25 = Bm25Index::build(&bm25_inputs, Bm25Params::default());

        let mut hnsw = HnswIndex::new(dim, HnswConfig::default());
        let mut chunk_map = HashMap::with_capacity(all_chunks.len());
        let mut emb_map = HashMap::with_capacity(all_chunks.len());

        for chunk in all_chunks {
            let vec = embed_text_hashed(&chunk.text, dim);
            hnsw.insert(chunk.id, vec.clone());
            emb_map.insert(chunk.id, vec);
            chunk_map.insert(chunk.id, chunk);
        }

        Self {
            dim,
            chunks: chunk_map,
            embeddings: emb_map,
            bm25,
            hnsw,
        }
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn bm25_bytes(&self) -> usize {
        self.bm25.compressed_postings_bytes()
    }

    pub fn query(&self, query_text: &str, top_k: usize, mmr_lambda: f32) -> Vec<SearchHit> {
        let candidate_pool = (top_k * 4).max(16);
        let lexical_hits = self.bm25.search(query_text, candidate_pool);
        let q_vec = embed_text_hashed(query_text, self.dim);
        let dense_hits = self.hnsw.search(&q_vec, candidate_pool);

        let fused = reciprocal_rank_fusion(&lexical_hits, &dense_hits, 60.0, 1.0, 1.0);
        let diversified = mmr_diversify(&fused, &self.embeddings, mmr_lambda, top_k);

        diversified
            .into_iter()
            .filter_map(|(id, score, lr, dr)| {
                let c = self.chunks.get(&id)?;
                Some(SearchHit {
                    chunk_id: id,
                    doc_id: c.doc_id.clone(),
                    start_line: c.start_line,
                    end_line: c.end_line,
                    rrf_score: score,
                    lexical_rank: lr,
                    dense_rank: dr,
                    snippet: c.text.lines().take(3).collect::<Vec<_>>().join(" "),
                })
            })
            .collect()
    }

    /// Serializes chunk corpus into a deterministic binary snapshot `[MAGIC(8) | VERSION(4) | COUNT(4) | RECORDS... | CRC32(4)]`.
    pub fn serialize_corpus_snapshot(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"HYBRAG01");
        buf.extend_from_slice(&(self.dim as u32).to_le_bytes());
        let mut ordered: Vec<&Chunk> = self.chunks.values().collect();
        ordered.sort_by_key(|c| c.id);
        buf.extend_from_slice(&(ordered.len() as u32).to_le_bytes());

        for c in ordered {
            buf.extend_from_slice(&c.id.to_le_bytes());
            buf.extend_from_slice(&(c.start_line as u32).to_le_bytes());
            buf.extend_from_slice(&(c.end_line as u32).to_le_bytes());
            let doc_bytes = c.doc_id.as_bytes();
            buf.extend_from_slice(&(doc_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(doc_bytes);
            let txt_bytes = c.text.as_bytes();
            buf.extend_from_slice(&(txt_bytes.len() as u32).to_le_bytes());
            buf.extend_from_slice(txt_bytes);
        }

        let checksum = crc32_ieee(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Verifies CRC32 integrity of a binary snapshot and returns `(dim, chunk_count)`.
    pub fn verify_snapshot(bytes: &[u8]) -> Result<(usize, usize), &'static str> {
        if bytes.len() < 20 || &bytes[0..8] != b"HYBRAG01" {
            return Err("invalid magic header");
        }
        let payload = &bytes[..bytes.len() - 4];
        let stored_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
        if crc32_ieee(payload) != stored_crc {
            return Err("CRC32 checksum mismatch - corrupted snapshot");
        }
        let dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        Ok((dim, count))
    }
}
