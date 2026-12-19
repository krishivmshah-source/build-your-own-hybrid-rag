//! Structural & AST-Aware Code/Markdown Chunker
//.
//! Naive fixed-character chunking slices right through function signatures, struct definitions,
//! and Markdown code blocks, destroying retrieval recall. Here we build a boundary-aware
//! syntactic chunker with overlap and deterministic FNV-1a 64-bit content addressing.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub id: u64,
    pub doc_id: String,
    pub start_line: usize,
    pub end_line: usize,
    pub scope_header: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct ChunkerConfig {
    pub target_tokens: usize,
    pub max_tokens: usize,
    pub overlap_lines: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            target_tokens: 96,
            max_tokens: 160,
            overlap_lines: 2,
        }
    }
}

/// Deterministic 64-bit FNV-1a hash for content-addressed chunk IDs.
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &byte in data {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x00000100000001b3);
    }
    hash
}

/// Fast whitespace + punctuation token count estimator.
pub fn estimate_tokens(line: &str) -> usize {
    let mut count = 0usize;
    let mut in_word = false;
    for ch in line.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            if !in_word {
                count += 1;
                in_word = true;
            }
        } else {
            in_word = false;
            if !ch.is_whitespace() {
                count += 1;
            }
        }
    }
    count.max(1)
}

/// Detects top-level syntactic boundaries across Rust, Python, Go, C, and Markdown.
fn is_syntactic_boundary(line: &str, in_code_fence: bool) -> bool {
    let trimmed = line.trim_start();
    let indent = line.len() - trimmed.len();

    if trimmed.starts_with("```") {
        return !in_code_fence;
    }
    if in_code_fence {
        return false;
    }
    if trimmed.starts_with('#') && trimmed.chars().take_while(|&c| c == '#').count() <= 4 {
        return true;
    }
    if indent == 0 {
        let prefixes = [
            "pub fn ",
            "fn ",
            "async fn ",
            "pub async fn ",
            "pub struct ",
            "struct ",
            "pub enum ",
            "enum ",
            "impl ",
            "impl<",
            "trait ",
            "pub trait ",
            "def ",
            "async def ",
            "class ",
            "func ",
        ];
        return prefixes.iter().any(|p| trimmed.starts_with(p));
    }
    false
}

pub fn chunk_document(doc_id: &str, source: &str, cfg: &ChunkerConfig) -> Vec<Chunk> {
    let lines: Vec<&str> = source.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut start_idx = 0usize;
    let mut current_tokens = 0usize;
    let mut current_scope: Option<String> = None;
    let mut in_fence = false;

    for (idx, &line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        let boundary = is_syntactic_boundary(line, in_fence);

        if trimmed.starts_with("```") {
            in_fence = !in_fence;
        }

        let line_tokens = estimate_tokens(line);
        let should_flush = idx > start_idx
            && ((boundary && current_tokens >= cfg.target_tokens / 2)
                || (current_tokens + line_tokens > cfg.max_tokens));

        if should_flush {
            emit_chunk(&mut chunks, doc_id, &lines, start_idx, idx - 1, &current_scope);
            start_idx = if boundary {
                idx
            } else {
                idx.saturating_sub(cfg.overlap_lines).max(start_idx + 1)
            };
            current_tokens = lines[start_idx..idx]
                .iter()
                .map(|l| estimate_tokens(l))
                .sum();
        }

        if boundary {
            current_scope = Some(trimmed.to_string());
        }
        current_tokens += line_tokens;
    }

    if start_idx < lines.len() {
        emit_chunk(
            &mut chunks,
            doc_id,
            &lines,
            start_idx,
            lines.len() - 1,
            &current_scope,
        );
    }

    chunks
}

fn emit_chunk(
    out: &mut Vec<Chunk>,
    doc_id: &str,
    lines: &[&str],
    start_idx: usize,
    end_idx: usize,
    scope: &Option<String>,
) {
    let body = lines[start_idx..=end_idx].join("\n");
    if body.trim().is_empty() {
        return;
    }
    let mut fingerprint = Vec::with_capacity(doc_id.len() + body.len() + 16);
    fingerprint.extend_from_slice(doc_id.as_bytes());
    fingerprint.push(b':');
    fingerprint.extend_from_slice(&start_idx.to_le_bytes());
    fingerprint.extend_from_slice(body.as_bytes());

    out.push(Chunk {
        id: fnv1a_64(&fingerprint),
        doc_id: doc_id.to_string(),
        start_line: start_idx + 1,
        end_line: end_idx + 1,
        scope_header: scope.clone(),
        text: body,
    });
}
