//! Hierarchical Navigable Small World (HNSW) Multi-Layer Graph Vector Index
//.
//! Full zero-dependency implementation of Malkov & Yashunin (IEEE TPAMI 2018):
//! - Deterministic SplitMix64 PRNG for geometric layer assignment: `l = floor(-ln(U) * m_L)`
//! - Greedy single-beam upper-layer descent + multi-beam `ef_construction` candidate search
//! - Algorithm 4 heuristic neighbor diversity selection (prevents hub clustering in skewed manifolds)
//! - Deterministic Feature-Hashing Character/Token N-gram Embedder for local zero-model testing
//!   plus arbitrary external dense embedding ingestion (`Vec<f32>`).

use std::collections::{BinaryHeap, HashSet};
use std::cmp::Ordering;

#[derive(Debug, Clone, Copy)]
struct ScoredNode {
    dist: f32,
    node_idx: usize,
}

impl PartialEq for ScoredNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist && self.node_idx == other.node_idx
    }
}
impl Eq for ScoredNode {}

// Min-heap wrapper (smallest distance popped first)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MinCandidate(ScoredNode);

impl Ord for MinCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .dist
            .partial_cmp(&self.0.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.0.node_idx.cmp(&self.0.node_idx))
    }
}
impl PartialOrd for MinCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// Max-heap wrapper (largest/worst distance popped first)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MaxResult(ScoredNode);

impl Ord for MaxResult {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .dist
            .partial_cmp(&other.0.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.0.node_idx.cmp(&other.0.node_idx))
    }
}
impl PartialOrd for MaxResult {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
pub struct HnswConfig {
    pub m: usize,
    pub m_max0: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 12,
            m_max0: 24,
            ef_construction: 64,
            ef_search: 48,
            seed: 0x5EED_CAFE_BAAD_F00D,
        }
    }
}

#[derive(Debug, Clone)]
struct HnswNode {
    ext_id: u64,
    vector: Vec<f32>, // L2-normalized vector so cosine distance == 1.0 - dot(a, b)
    /// `neighbors[level]` stores adjacent `node_idx` edges at `level`
    neighbors: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
pub struct HnswIndex {
    dim: usize,
    cfg: HnswConfig,
    level_mult: f64,
    rng_state: u64,
    nodes: Vec<HnswNode>,
    entry_point: Option<usize>,
    max_level: usize,
}

pub fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

/// 8-way unrolled dot-product distance (`1.0 - cosine_similarity`) for unit vectors.
#[inline]
pub fn cosine_distance_unit(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let chunks = a.len() / 8;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    for c in 0..chunks {
        let base = c * 8;
        acc0 += a[base] * b[base] + a[base + 1] * b[base + 1];
        acc1 += a[base + 2] * b[base + 2] + a[base + 3] * b[base + 3];
        acc2 += a[base + 4] * b[base + 4] + a[base + 5] * b[base + 5];
        acc3 += a[base + 6] * b[base + 6] + a[base + 7] * b[base + 7];
    }
    let mut dot = (acc0 + acc1) + (acc2 + acc3);
    for i in (chunks * 8)..a.len() {
        dot += a[i] * b[i];
    }
    (1.0 - dot).max(0.0)
}

/// Signed random-projection / feature-hashing embedder (Weinberger et al., ICML 2009)
/// combining word unigrams, bigrams, and character 3-grams into a dense L2-normalized vector.
pub fn embed_text_hashed(text: &str, dim: usize) -> Vec<f32> {
    let mut vec = vec![0.0f32; dim];
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| s.len() >= 2)
        .collect();

    for (i, &w) in words.iter().enumerate() {
        accumulate_feature(&mut vec, w.as_bytes(), 2.0);
        if i + 1 < words.len() {
            let mut bigram = String::with_capacity(w.len() + words[i + 1].len() + 1);
            bigram.push_str(w);
            bigram.push('_');
            bigram.push_str(words[i + 1]);
            accumulate_feature(&mut vec, bigram.as_bytes(), 1.5);
        }
        let bytes = w.as_bytes();
        if bytes.len() >= 3 {
            for win in bytes.windows(3) {
                accumulate_feature(&mut vec, win, 0.45);
            }
        }
    }
    l2_normalize(vec)
}

fn accumulate_feature(vec: &mut [f32], feat: &[u8], weight: f32) {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    for &b in feat {
        h ^= b as u64;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h ^= h >> 27;
    let bucket = (h as usize) % vec.len();
    let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
    vec[bucket] += sign * weight;
}

impl HnswIndex {
    pub fn new(dim: usize, cfg: HnswConfig) -> Self {
        assert!(dim > 0, "vector dimension must be > 0");
        let level_mult = 1.0 / (cfg.m.max(2) as f64).ln();
        Self {
            dim,
            rng_state: cfg.seed,
            cfg,
            level_mult,
            nodes: Vec::new(),
            entry_point: None,
            max_level: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn max_level(&self) -> usize {
        self.max_level
    }

    fn next_u64(&mut self) -> u64 {
        // SplitMix64 deterministic PRNG
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn sample_level(&mut self) -> usize {
        let u = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
        ((-u.ln() * self.level_mult).floor() as usize).min(16)
    }

    pub fn insert(&mut self, ext_id: u64, raw_vector: Vec<f32>) {
        assert_eq!(raw_vector.len(), self.dim, "dimension mismatch");
        let vector = l2_normalize(raw_vector);
        let node_level = self.sample_level();
        let new_idx = self.nodes.len();

        self.nodes.push(HnswNode {
            ext_id,
            vector,
            neighbors: vec![Vec::new(); node_level + 1],
        });

        let Some(mut curr_ep) = self.entry_point else {
            self.entry_point = Some(new_idx);
            self.max_level = node_level;
            return;
        };

        let q_vec = self.nodes[new_idx].vector.clone();
        let mut curr_dist = cosine_distance_unit(&q_vec, &self.nodes[curr_ep].vector);

        // Phase 1: Greedy 1-NN descent through upper layers above `node_level`.
        if self.max_level > node_level {
            for lc in ((node_level + 1)..=self.max_level).rev() {
                let mut improved = true;
                while improved {
                    improved = false;
                    for &nb in &self.nodes[curr_ep].neighbors[lc] {
                        let d = cosine_distance_unit(&q_vec, &self.nodes[nb].vector);
                        if d < curr_dist {
                            curr_dist = d;
                            curr_ep = nb;
                            improved = true;
                        }
                    }
                }
            }
        }

        // Phase 2: Beam search & diverse bidirectional linking from `min(node_level, max_level)` down to 0.
        let top_connect_level = node_level.min(self.max_level);
        for lc in (0..=top_connect_level).rev() {
            let candidates = self.search_layer(&q_vec, curr_ep, self.cfg.ef_construction, lc);
            if let Some(best) = candidates.first() {
                curr_ep = best.node_idx;
            }
            let m_limit = if lc == 0 { self.cfg.m_max0 } else { self.cfg.m };
            let chosen = self.select_neighbors_heuristic(&q_vec, &candidates, self.cfg.m);

            self.nodes[new_idx].neighbors[lc] = chosen.clone();

            for nb in chosen {
                if !self.nodes[nb].neighbors[lc].contains(&new_idx) {
                    self.nodes[nb].neighbors[lc].push(new_idx);
                }
                if self.nodes[nb].neighbors[lc].len() > m_limit {
                    let nb_vec = self.nodes[nb].vector.clone();
                    let pool: Vec<ScoredNode> = self.nodes[nb].neighbors[lc]
                        .iter()
                        .map(|&cand| ScoredNode {
                            dist: cosine_distance_unit(&nb_vec, &self.nodes[cand].vector),
                            node_idx: cand,
                        })
                        .collect();
                    let pruned = self.select_neighbors_heuristic(&nb_vec, &pool, m_limit);
                    self.nodes[nb].neighbors[lc] = pruned;
                }
            }
        }

        if node_level > self.max_level {
            self.max_level = node_level;
            self.entry_point = Some(new_idx);
        }
    }

    /// Algorithm 4 from Malkov & Yashunin: selects neighbors that are closer to `base_vec`
    /// than to any already-selected neighbor, preserving long-range highway diversity.
    fn select_neighbors_heuristic(
        &self,
        _base_vec: &[f32],
        candidates: &[ScoredNode],
        m: usize,
    ) -> Vec<usize> {
        let mut sorted = candidates.to_vec();
        sorted.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));

        let mut selected: Vec<usize> = Vec::with_capacity(m);
        let mut discarded: Vec<usize> = Vec::new();

        for cand in &sorted {
            if selected.len() >= m {
                break;
            }
            let cand_vec = &self.nodes[cand.node_idx].vector;
            let occluded = selected.iter().any(|&sel_idx| {
                cosine_distance_unit(cand_vec, &self.nodes[sel_idx].vector) < cand.dist
            });
            if !occluded {
                selected.push(cand.node_idx);
            } else {
                discarded.push(cand.node_idx);
            }
        }

        for extra in discarded {
            if selected.len() >= m {
                break;
            }
            selected.push(extra);
        }
        selected
    }

    fn search_layer(
        &self,
        query: &[f32],
        entry: usize,
        ef: usize,
        level: usize,
    ) -> Vec<ScoredNode> {
        let entry_dist = cosine_distance_unit(query, &self.nodes[entry].vector);
        let initial = ScoredNode {
            dist: entry_dist,
            node_idx: entry,
        };

        let mut visited = HashSet::with_capacity(ef * 2);
        visited.insert(entry);

        let mut candidates = BinaryHeap::new();
        let mut results = BinaryHeap::new();
        candidates.push(MinCandidate(initial));
        results.push(MaxResult(initial));

        while let Some(MinCandidate(curr)) = candidates.pop() {
            let worst_dist = results.peek().map(|r| r.0.dist).unwrap_or(f32::INFINITY);
            if curr.dist > worst_dist && results.len() >= ef {
                break;
            }

            if level < self.nodes[curr.node_idx].neighbors.len() {
                for &nb in &self.nodes[curr.node_idx].neighbors[level] {
                    if !visited.insert(nb) {
                        continue;
                    }
                    let d = cosine_distance_unit(query, &self.nodes[nb].vector);
                    let worst = results.peek().map(|r| r.0.dist).unwrap_or(f32::INFINITY);
                    if d < worst || results.len() < ef {
                        let sn = ScoredNode {
                            dist: d,
                            node_idx: nb,
                        };
                        candidates.push(MinCandidate(sn));
                        results.push(MaxResult(sn));
                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<ScoredNode> = results.into_iter().map(|r| r.0).collect();
        out.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        out
    }

    pub fn search(&self, raw_query: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        if top_k == 0 {
            return Vec::new();
        }
        let Some(mut curr_ep) = self.entry_point else {
            return Vec::new();
        };
        let query = l2_normalize(raw_query.to_vec());
        let mut curr_dist = cosine_distance_unit(&query, &self.nodes[curr_ep].vector);

        for lc in (1..=self.max_level).rev() {
            let mut improved = true;
            while improved {
                improved = false;
                for &nb in &self.nodes[curr_ep].neighbors[lc] {
                    let d = cosine_distance_unit(&query, &self.nodes[nb].vector);
                    if d < curr_dist {
                        curr_dist = d;
                        curr_ep = nb;
                        improved = true;
                    }
                }
            }
        }

        let ef = self.cfg.ef_search.max(top_k);
        let hits = self.search_layer(&query, curr_ep, ef, 0);
        hits.into_iter()
            .take(top_k)
            .map(|sn| (self.nodes[sn.node_idx].ext_id, 1.0 - sn.dist))
            .collect()
    }

    /// Exact brute-force scan used to benchmark HNSW Recall@K.
    pub fn exact_brute_force(&self, raw_query: &[f32], top_k: usize) -> Vec<(u64, f32)> {
        let query = l2_normalize(raw_query.to_vec());
        let mut all: Vec<(u64, f32)> = self
            .nodes
            .iter()
            .map(|n| (n.ext_id, 1.0 - cosine_distance_unit(&query, &n.vector)))
            .collect();
        all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        all.truncate(top_k);
        all
    }
}
