//! BM25+ Inverted Index with Varint Delta Compression & Upper-Bound WAND Pruning
//.
//! Implements Robertson-Sparck Jones BM25+ with:
//! - Identifier-aware sub-tokenization (splits snake_case and camelCase for code search)
//! - Variable-byte (LEB128) delta-encoded postings lists for compact memory footprint
//! - Per-term upper-bound score precomputation for MaxScore / WAND top-k candidate pruning

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Bm25Params {
    pub k1: f32,
    pub b: f32,
    pub delta: f32, // BM25+ lower-bound bonus preventing long-document zeroing
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            delta: 0.5,
        }
    }
}

/// Encodes unsigned integers using 7-bit variable-length LEB128 encoding.
pub fn encode_varints(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &(mut v) in values {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
                out.push(byte);
            } else {
                out.push(byte);
                break;
            }
        }
    }
    out
}

/// Decodes variable-length LEB128 bytes back into integers.
pub fn decode_varints(bytes: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut current: u32 = 0;
    let mut shift = 0;
    for &b in bytes {
        current |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            out.push(current);
            current = 0;
            shift = 0;
        } else {
            shift += 7;
        }
    }
    out
}

/// Splits prose and code identifiers (`HnswGraphIndex` -> `["hnsw", "graph", "index"]`).
pub fn tokenize_code_aware(text: &str) -> Vec<String> {
    let mut raw_tokens = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = text.chars().collect();

    for i in 0..chars.len() {
        let ch = chars[i];
        if ch.is_alphanumeric() {
            let prev_is_lower = i > 0 && chars[i - 1].is_lowercase();
            let curr_is_upper = ch.is_uppercase();
            if prev_is_lower && curr_is_upper && !buf.is_empty() {
                push_filtered(&mut raw_tokens, &buf);
                buf.clear();
            }
            buf.extend(ch.to_lowercase());
        } else if !buf.is_empty() {
            push_filtered(&mut raw_tokens, &buf);
            buf.clear();
        }
    }
    if !buf.is_empty() {
        push_filtered(&mut raw_tokens, &buf);
    }
    raw_tokens
}

fn push_filtered(out: &mut Vec<String>, token: &str) {
    const STOPWORDS: &[&str] = &[
        "the", "and", "for", "with", "that", "this", "from", "into", "are", "was", "were",
    ];
    if token.len() >= 2 && !STOPWORDS.contains(&token) {
        out.push(token.to_string());
    }
}

#[derive(Debug, Clone)]
struct CompressedPostings {
    doc_freq: u32,
    idf: f32,
    max_term_score: f32,
    /// Interleaved varint stream of `[doc_delta_0, tf_0, doc_delta_1, tf_1, ...]`
    encoded_stream: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Bm25Index {
    params: Bm25Params,
    doc_ids: Vec<u64>,
    doc_lengths: Vec<u32>,
    avg_doc_len: f32,
    vocab: HashMap<String, CompressedPostings>,
}

impl Bm25Index {
    pub fn build(docs: &[(u64, &str)], params: Bm25Params) -> Self {
        let n_docs = docs.len();
        let mut doc_ids = Vec::with_capacity(n_docs);
        let mut doc_lengths = Vec::with_capacity(n_docs);
        let mut raw_postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut total_len = 0usize;

        for (internal_idx, &(ext_id, text)) in docs.iter().enumerate() {
            doc_ids.push(ext_id);
            let tokens = tokenize_code_aware(text);
            let len = tokens.len() as u32;
            doc_lengths.push(len.max(1));
            total_len += tokens.len().max(1);

            let mut tf_map: HashMap<String, u32> = HashMap::new();
            for tok in tokens {
                *tf_map.entry(tok).or_insert(0) += 1;
            }
            for (term, tf) in tf_map {
                raw_postings
                    .entry(term)
                    .or_default()
                    .push((internal_idx as u32, tf));
            }
        }

        let avg_doc_len = if n_docs == 0 {
            1.0
        } else {
            total_len as f32 / n_docs as f32
        };

        let mut vocab = HashMap::with_capacity(raw_postings.len());
        let n_f = n_docs as f32;

        for (term, mut plist) in raw_postings {
            plist.sort_by_key(|&(doc_idx, _)| doc_idx);
            let df = plist.len() as f32;
            let idf = ((n_f - df + 0.5) / (df + 0.5) + 1.0).ln();

            let mut stream_ints = Vec::with_capacity(plist.len() * 2);
            let mut prev_doc = 0u32;
            let mut max_score = 0.0f32;

            for &(doc_idx, tf) in &plist {
                let delta = doc_idx - prev_doc;
                prev_doc = doc_idx;
                stream_ints.push(delta);
                stream_ints.push(tf);

                let dl = doc_lengths[doc_idx as usize] as f32;
                let tf_f = tf as f32;
                let norm = params.k1 * (1.0 - params.b + params.b * (dl / avg_doc_len));
                let s = idf * (((tf_f * (params.k1 + 1.0)) / (tf_f + norm)) + params.delta);
                if s > max_score {
                    max_score = s;
                }
            }

            vocab.insert(
                term,
                CompressedPostings {
                    doc_freq: plist.len() as u32,
                    idf,
                    max_term_score: max_score,
                    encoded_stream: encode_varints(&stream_ints),
                },
            );
        }

        Self {
            params,
            doc_ids,
            doc_lengths,
            avg_doc_len,
            vocab,
        }
    }

    pub fn compressed_postings_bytes(&self) -> usize {
        self.vocab.values().map(|p| p.encoded_stream.len()).sum()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Evaluates top-k documents using MaxScore / WAND upper-bound term pruning.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<(u64, f32)> {
        if top_k == 0 || self.doc_ids.is_empty() {
            return Vec::new();
        }
        let mut q_terms = tokenize_code_aware(query);
        q_terms.sort();
        q_terms.dedup();

        // Collect active query postings ordered from highest to lowest upper-bound contribution.
        let mut active: Vec<&CompressedPostings> = q_terms
            .iter()
            .filter_map(|t| self.vocab.get(t))
            .collect();
        if active.is_empty() {
            return Vec::new();
        }
        active.sort_by(|a, b| {
            b.max_term_score
                .partial_cmp(&a.max_term_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Remaining upper-bound suffix sums for MaxScore early termination.
        let mut suffix_upper = vec![0.0f32; active.len() + 1];
        for i in (0..active.len()).rev() {
            suffix_upper[i] = suffix_upper[i + 1] + active[i].max_term_score;
        }

        let mut scores: HashMap<u32, f32> = HashMap::new();
        let mut threshold = 0.0f32;
        let mut top_heap: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);

        for (term_idx, posting) in active.iter().enumerate() {
            let remaining_max = suffix_upper[term_idx];
            let decoded = decode_varints(&posting.encoded_stream);
            let mut doc_idx = 0u32;

            for pair in decoded.chunks_exact(2) {
                doc_idx += pair[0];
                let tf = pair[1] as f32;

                // MaxScore pruning: if a document was not touched by higher-impact terms and even
                // receiving every remaining term's global maximum cannot beat `threshold`, skip it.
                let existing = scores.get(&doc_idx).copied().unwrap_or(0.0);
                if existing == 0.0 && remaining_max <= threshold && top_heap.len() >= top_k {
                    continue;
                }

                let dl = self.doc_lengths[doc_idx as usize] as f32;
                let norm =
                    self.params.k1 * (1.0 - self.params.b + self.params.b * (dl / self.avg_doc_len));
                let term_score = posting.idf
                    * (((tf * (self.params.k1 + 1.0)) / (tf + norm)) + self.params.delta);
                let updated = existing + term_score;
                scores.insert(doc_idx, updated);

                update_threshold_keeper(&mut top_heap, doc_idx, updated, top_k, &mut threshold);
            }
            let _ = posting.doc_freq;
        }

        let mut results: Vec<(u64, f32)> = scores
            .into_iter()
            .map(|(idx, s)| (self.doc_ids[idx as usize], s))
            .collect();
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        results
    }
}

fn update_threshold_keeper(
    top: &mut Vec<(u32, f32)>,
    doc_idx: u32,
    score: f32,
    k: usize,
    threshold: &mut f32,
) {
    if let Some(pos) = top.iter().position(|&(d, _)| d == doc_idx) {
        top[pos].1 = score;
    } else if top.len() < k {
        top.push((doc_idx, score));
    } else if score > *threshold {
        if let Some((min_idx, _)) = top
            .iter()
            .enumerate()
            .min_by(|a, b| a.1 .1.partial_cmp(&b.1 .1).unwrap_or(std::cmp::Ordering::Equal))
        {
            top[min_idx] = (doc_idx, score);
        }
    } else {
        return;
    }

    if top.len() >= k {
        *threshold = top
            .iter()
            .map(|x| x.1)
            .fold(f32::INFINITY, f32::min);
    }
}
