use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyType};
use rayon::prelude::*;
use regex::Regex;
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{json, Map, Value};

pub const DEFAULT_VOCAB_SIZE: usize = 8192;
pub const BYTE_OFFSET: usize = 16;
pub const MERGE_OFFSET: usize = 272;

pub const RESERVED_SPECIAL_TOKENS: [&str; 16] = [
    "<|endoftext|>",
    "<|bos|>",
    "<|pad|>",
    "<|unk|>",
    "<|think|>",
    "<|/think|>",
    "<|code|>",
    "<|/code|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|reserved_11|>",
    "<|reserved_12|>",
    "<|reserved_13|>",
    "<|reserved_14|>",
    "<|reserved_15|>",
];

/// Single-pass left-to-right alternation regex:
/// 1. Indentation & newlines FIRST: {8}, {4}, {2}, \t, \n\n, \n
/// 2. Atomic multi-char code/math operators (with optional single leading space so
///    trailing space-punctuation branch cannot split operators like ` ==`):
/// 3. Strict single ASCII digits (NO leading space): [0-9]
/// 4. Word-prefix grouping: ` ?\p{L}+`
/// 5. Remaining single non-whitespace symbol (optional leading space) or single whitespace
pub const PRETOKENIZE_PATTERN: &str =
    r"(?: {8}| {4}| {2}|\t|\n\n|\n)| ?(?:==|!=|<=|>=|->|=>|:=|\*\*|//|\+=|-=|\*=|/=|<<|>>|&&|\|\|)|[0-9]| ?\p{L}+| ?[^\s\p{L}0-9]|\s";

#[derive(Clone, Eq, PartialEq)]
struct HeapEntry {
    count: i64,
    pair: (u16, u16),
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| Reverse(self.pair).cmp(&Reverse(other.pair)))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct WordEntry {
    tokens: Vec<u16>,
    count: u64,
}

fn build_special_regex() -> Regex {
    let escaped: Vec<String> = RESERVED_SPECIAL_TOKENS
        .iter()
        .map(|tok| regex::escape(tok))
        .collect();
    Regex::new(&escaped.join("|")).expect("valid special token regex")
}

fn build_pretokenize_regex() -> Regex {
    Regex::new(PRETOKENIZE_PATTERN).expect("valid pretokenize regex")
}

/// GPT-2's bijective printable UTF-8 byte-to-unicode mapping, used strictly as
/// string labels for raw byte tokens mapped at exact IDs 16..271 so Hugging Face
/// `tokenizers` `ByteLevel(use_regex=False)` decodes merged multi-byte tokens losslessly
/// without altering token IDs.
fn bytes_to_unicode_table() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut table = ['\0'; 256];
    let mut next_extra = 256u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(next_extra).unwrap();
            next_extra += 1;
        }
    }
    table
}

fn pack_pair(a: u16, b: u16) -> u32 {
    ((a as u32) << 16) | (b as u32)
}

#[inline]
fn apply_merge_to_tokens(tokens: &mut Vec<u16>, a: u16, b: u16, new_id: u16) {
    if tokens.len() < 2 {
        return;
    }
    let mut i = 0usize;
    let mut write = 0usize;
    let len = tokens.len();
    while i < len {
        if i + 1 < len && tokens[i] == a && tokens[i + 1] == b {
            tokens[write] = new_id;
            write += 1;
            i += 2;
        } else {
            tokens[write] = tokens[i];
            write += 1;
            i += 1;
        }
    }
    tokens.truncate(write);
}

#[inline]
fn bpe_encode_piece(
    bytes: &[u8],
    merge_ranks: &FxHashMap<u32, (u16, usize)>,
    cache: &mut FxHashMap<Vec<u8>, Vec<u16>>,
) -> Vec<u16> {
    if bytes.is_empty() {
        return Vec::new();
    }
    if bytes.len() == 1 {
        return vec![BYTE_OFFSET as u16 + bytes[0] as u16];
    }
    if let Some(cached) = cache.get(bytes) {
        return cached.clone();
    }

    let mut word: Vec<u16> = bytes.iter().map(|&b| BYTE_OFFSET as u16 + b as u16).collect();
    while word.len() >= 2 {
        let mut best_rank = usize::MAX;
        let mut best_pair = (0u16, 0u16);
        let mut best_merged = 0u16;
        for w in word.windows(2) {
            if let Some(&(merged, rank)) = merge_ranks.get(&pack_pair(w[0], w[1])) {
                if rank < best_rank {
                    best_rank = rank;
                    best_pair = (w[0], w[1]);
                    best_merged = merged;
                }
            }
        }
        if best_rank == usize::MAX {
            break;
        }
        apply_merge_to_tokens(&mut word, best_pair.0, best_pair.1, best_merged);
    }

    if cache.len() < 65_536 {
        cache.insert(bytes.to_vec(), word.clone());
    }
    word
}

const STATIC_CACHE_LIMIT: usize = 32_768;

#[pyclass(module = "laugh_tok")]
pub struct LaughTokenizer {
    vocab_size: usize,
    merges: Vec<(u16, u16)>,
    merge_ranks: FxHashMap<u32, (u16, usize)>,
    vocab_bytes: Vec<Vec<u8>>,
    special_to_id: FxHashMap<String, u16>,
    static_cache: FxHashMap<Vec<u8>, Vec<u16>>,
    special_re: Regex,
    pretok_re: Regex,
}

impl LaughTokenizer {
    fn from_merges(vocab_size: usize, merges: Vec<(u16, u16)>) -> PyResult<Self> {
        if vocab_size < MERGE_OFFSET || vocab_size > 65_536 {
            return Err(PyValueError::new_err(format!(
                "vocab_size must be in [{MERGE_OFFSET}, 65536], got {vocab_size}"
            )));
        }
        if MERGE_OFFSET + merges.len() > vocab_size {
            return Err(PyValueError::new_err(format!(
                "Too many merges ({}) for vocab_size={vocab_size}",
                merges.len()
            )));
        }

        let mut vocab_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        let mut special_to_id = FxHashMap::default();
        for (idx, &sp) in RESERVED_SPECIAL_TOKENS.iter().enumerate() {
            special_to_id.insert(sp.to_string(), idx as u16);
            vocab_bytes.push(sp.as_bytes().to_vec());
        }
        for b in 0..=255u8 {
            vocab_bytes.push(vec![b]);
        }

        let mut merge_ranks = FxHashMap::with_capacity_and_hasher(merges.len(), Default::default());
        for (rank, &(a, b)) in merges.iter().enumerate() {
            let new_id = (MERGE_OFFSET + rank) as u16;
            if (a as usize) >= vocab_bytes.len()
                || (b as usize) >= vocab_bytes.len()
                || (a as usize) < BYTE_OFFSET
                || (b as usize) < BYTE_OFFSET
            {
                return Err(PyValueError::new_err(format!(
                    "Invalid merge pair ({a}, {b}) at rank {rank}"
                )));
            }
            let mut combined = Vec::with_capacity(vocab_bytes[a as usize].len() + vocab_bytes[b as usize].len());
            combined.extend_from_slice(&vocab_bytes[a as usize]);
            combined.extend_from_slice(&vocab_bytes[b as usize]);
            vocab_bytes.push(combined);
            merge_ranks.insert(pack_pair(a, b), (new_id, rank));
        }

        let effective_vocab_size = MERGE_OFFSET + merges.len();
        Ok(Self {
            vocab_size: effective_vocab_size,
            merges,
            merge_ranks,
            vocab_bytes,
            special_to_id,
            static_cache: FxHashMap::default(),
            special_re: build_special_regex(),
            pretok_re: build_pretokenize_regex(),
        })
    }

    fn warm_static_cache(&mut self, top_pretokens: &[Vec<u8>]) {
        if top_pretokens.is_empty() {
            return;
        }
        let encoded: Vec<(Vec<u8>, Vec<u16>)> = top_pretokens
            .par_iter()
            .filter(|b| b.len() >= 2)
            .map(|piece| {
                let mut local = FxHashMap::default();
                let ids = bpe_encode_piece(piece, &self.merge_ranks, &mut local);
                (piece.clone(), ids)
            })
            .collect();
        self.static_cache = FxHashMap::with_capacity_and_hasher(encoded.len(), Default::default());
        for (k, v) in encoded {
            self.static_cache.insert(k, v);
        }
    }

    fn encode_text_with_cache(
        &self,
        text: &str,
        add_bos: bool,
        add_eos: bool,
        cache: &mut FxHashMap<Vec<u8>, Vec<u16>>,
        out: &mut Vec<u16>,
    ) {
        if add_bos {
            out.push(1);
        }
        if !text.is_empty() {
            if text.contains("<|") {
                let mut pos = 0usize;
                for m in self.special_re.find_iter(text) {
                    if m.start() > pos {
                        self.encode_plain_span(&text[pos..m.start()], cache, out);
                    }
                    if let Some(&sid) = self.special_to_id.get(m.as_str()) {
                        out.push(sid);
                    }
                    pos = m.end();
                }
                if pos < text.len() {
                    self.encode_plain_span(&text[pos..], cache, out);
                }
            } else {
                self.encode_plain_span(text, cache, out);
            }
        }
        if add_eos {
            out.push(0);
        }
    }

    fn encode_plain_span(
        &self,
        span: &str,
        cache: &mut FxHashMap<Vec<u8>, Vec<u16>>,
        out: &mut Vec<u16>,
    ) {
        for m in self.pretok_re.find_iter(span) {
            let piece_bytes = m.as_str().as_bytes();
            if piece_bytes.len() == 1 {
                out.push(BYTE_OFFSET as u16 + piece_bytes[0] as u16);
                continue;
            }
            if let Some(cached) = self.static_cache.get(piece_bytes) {
                out.extend_from_slice(cached);
                continue;
            }
            if let Some(cached) = cache.get(piece_bytes) {
                out.extend_from_slice(cached);
                continue;
            }
            let encoded = bpe_encode_piece(piece_bytes, &self.merge_ranks, cache);
            out.extend_from_slice(&encoded);
        }
    }

    fn encode_text_u16_le_bytes(
        &self,
        text: &str,
        add_bos: bool,
        add_eos: bool,
        cache: &mut FxHashMap<Vec<u8>, Vec<u16>>,
        scratch: &mut Vec<u16>,
        out_bytes: &mut Vec<u8>,
    ) {
        scratch.clear();
        self.encode_text_with_cache(text, add_bos, add_eos, cache, scratch);
        out_bytes.reserve(scratch.len() * 2);
        for &id in scratch.iter() {
            out_bytes.extend_from_slice(&id.to_le_bytes());
        }
    }
}

#[pymethods]
impl LaughTokenizer {
    #[getter]
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[getter]
    fn eos_token_id(&self) -> u16 {
        0
    }

    #[getter]
    fn bos_token_id(&self) -> u16 {
        1
    }

    #[getter]
    fn pad_token_id(&self) -> u16 {
        2
    }

    #[getter]
    fn unk_token_id(&self) -> u16 {
        3
    }

    #[getter]
    fn num_merges(&self) -> usize {
        self.merges.len()
    }

    #[getter]
    fn cached_pretokens(&self) -> usize {
        self.static_cache.len()
    }

    #[getter]
    fn pattern(&self) -> &'static str {
        PRETOKENIZE_PATTERN
    }

    #[getter]
    fn special_tokens<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (idx, &tok) in RESERVED_SPECIAL_TOKENS.iter().enumerate() {
            dict.set_item(tok, idx)?;
        }
        Ok(dict)
    }

    #[pyo3(signature = (text, add_bos=false, add_eos=false))]
    fn encode(&self, py: Python<'_>, text: &str, add_bos: bool, add_eos: bool) -> Vec<u16> {
        py.allow_threads(|| {
            let mut cache = FxHashMap::default();
            let mut out = Vec::with_capacity(text.len() / 2 + 4);
            self.encode_text_with_cache(text, add_bos, add_eos, &mut cache, &mut out);
            out
        })
    }

    #[pyo3(signature = (texts, add_bos=false, add_eos=true))]
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>, add_bos: bool, add_eos: bool) -> Vec<Vec<u16>> {
        if texts.is_empty() {
            return Vec::new();
        }
        py.allow_threads(|| {
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_size = (texts.len() + n_threads - 1) / n_threads;
            let chunk_size = chunk_size.clamp(1, 256);
            let chunks: Vec<Vec<Vec<u16>>> = texts
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut cache = FxHashMap::default();
                    let mut chunk_out = Vec::with_capacity(chunk.len());
                    for text in chunk {
                        let mut doc = Vec::with_capacity(text.len() / 2 + 4);
                        self.encode_text_with_cache(text, add_bos, add_eos, &mut cache, &mut doc);
                        chunk_out.push(doc);
                    }
                    chunk_out
                })
                .collect();
            let mut result = Vec::with_capacity(texts.len());
            for mut c in chunks {
                result.append(&mut c);
            }
            result
        })
    }

    #[pyo3(signature = (texts, add_bos=false, add_eos=true))]
    fn encode_to_u16_bytes<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        add_bos: bool,
        add_eos: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if texts.is_empty() {
            return Ok(PyBytes::new(py, &[]));
        }
        let chunks: Vec<Vec<u8>> = py.allow_threads(|| {
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_size = (texts.len() + n_threads - 1) / n_threads;
            let chunk_size = chunk_size.clamp(1, 256);
            texts
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut cache = FxHashMap::default();
                    let mut scratch = Vec::with_capacity(1024);
                    let approx_bytes: usize = chunk.iter().map(|s| s.len() + 4).sum();
                    let mut buf = Vec::with_capacity(approx_bytes);
                    for text in chunk {
                        self.encode_text_u16_le_bytes(
                            text,
                            add_bos,
                            add_eos,
                            &mut cache,
                            &mut scratch,
                            &mut buf,
                        );
                    }
                    buf
                })
                .collect()
        });
        let total_len: usize = chunks.iter().map(|c| c.len()).sum();
        PyBytes::new_with(py, total_len, |dst| {
            let mut offset = 0usize;
            for chunk in &chunks {
                let end = offset + chunk.len();
                dst[offset..end].copy_from_slice(chunk);
                offset = end;
            }
            Ok(())
        })
    }

    #[pyo3(signature = (ids, skip_special_tokens=false))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        for id in ids {
            let idx = id as usize;
            if idx >= self.vocab_size {
                return Err(PyValueError::new_err(format!(
                    "Token ID {id} out of range [0, {})",
                    self.vocab_size
                )));
            }
            if idx < BYTE_OFFSET {
                if !byte_buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&byte_buf));
                    byte_buf.clear();
                }
                if !skip_special_tokens {
                    out.push_str(RESERVED_SPECIAL_TOKENS[idx]);
                }
            } else {
                byte_buf.extend_from_slice(&self.vocab_bytes[idx]);
            }
        }
        if !byte_buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&byte_buf));
        }
        Ok(out)
    }

    fn save_hf_tokenizer(&self, out_dir: &str) -> PyResult<()> {
        let dir = Path::new(out_dir);
        fs::create_dir_all(dir)
            .map_err(|e| PyIOError::new_err(format!("Failed to create {out_dir}: {e}")))?;

        let b2u = bytes_to_unicode_table();
        let mut token_pieces: Vec<String> = Vec::with_capacity(self.vocab_size);
        let mut vocab_map = Map::with_capacity(self.vocab_size);

        for (idx, &sp) in RESERVED_SPECIAL_TOKENS.iter().enumerate() {
            let s = sp.to_string();
            vocab_map.insert(s.clone(), json!(idx));
            token_pieces.push(s);
        }
        for b in 0..=255u8 {
            let piece = b2u[b as usize].to_string();
            vocab_map.insert(piece.clone(), json!(BYTE_OFFSET + b as usize));
            token_pieces.push(piece);
        }

        let mut merge_strs: Vec<Value> = Vec::with_capacity(self.merges.len());
        for (rank, &(a, b)) in self.merges.iter().enumerate() {
            let left = token_pieces[a as usize].clone();
            let right = token_pieces[b as usize].clone();
            let merged = format!("{left}{right}");
            let new_id = MERGE_OFFSET + rank;
            merge_strs.push(json!([left, right]));
            vocab_map.insert(merged.clone(), json!(new_id));
            token_pieces.push(merged);
        }

        let added_tokens: Vec<Value> = RESERVED_SPECIAL_TOKENS
            .iter()
            .enumerate()
            .map(|(idx, &tok)| {
                json!({
                    "id": idx,
                    "content": tok,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();

        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": PRETOKENIZE_PATTERN },
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "<|unk|>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": Value::Object(vocab_map),
                "merges": Value::Array(merge_strs)
            }
        });

        let additional_specials: Vec<&str> = RESERVED_SPECIAL_TOKENS[4..].to_vec();
        let tokenizer_config = json!({
            "tokenizer_class": "PreTrainedTokenizerFast",
            "vocab_size": self.vocab_size,
            "bos_token": "<|bos|>",
            "eos_token": "<|endoftext|>",
            "pad_token": "<|pad|>",
            "unk_token": "<|unk|>",
            "additional_special_tokens": additional_specials,
            "clean_up_tokenization_spaces": false,
            "model_max_length": 10_000_000u64
        });

        let special_tokens_map = json!({
            "bos_token": "<|bos|>",
            "eos_token": "<|endoftext|>",
            "pad_token": "<|pad|>",
            "unk_token": "<|unk|>",
            "additional_special_tokens": RESERVED_SPECIAL_TOKENS[4..].to_vec()
        });

        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&tokenizer_json).map_err(|e| {
                PyIOError::new_err(format!("Failed to serialize tokenizer.json: {e}"))
            })? + "\n",
        )
        .map_err(|e| PyIOError::new_err(format!("Failed writing tokenizer.json: {e}")))?;

        fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string_pretty(&tokenizer_config).map_err(|e| {
                PyIOError::new_err(format!("Failed to serialize tokenizer_config.json: {e}"))
            })? + "\n",
        )
        .map_err(|e| PyIOError::new_err(format!("Failed writing tokenizer_config.json: {e}")))?;

        fs::write(
            dir.join("special_tokens_map.json"),
            serde_json::to_string_pretty(&special_tokens_map).map_err(|e| {
                PyIOError::new_err(format!("Failed to serialize special_tokens_map.json: {e}"))
            })? + "\n",
        )
        .map_err(|e| PyIOError::new_err(format!("Failed writing special_tokens_map.json: {e}")))?;

        Ok(())
    }

    #[classmethod]
    fn from_hf_tokenizer(_cls: &Bound<'_, PyType>, path: &str) -> PyResult<Self> {
        let p = Path::new(path);
        let tok_path = if p.is_dir() {
            p.join("tokenizer.json")
        } else {
            p.to_path_buf()
        };
        let raw = fs::read_to_string(&tok_path).map_err(|e| {
            PyIOError::new_err(format!("Failed reading {}: {e}", tok_path.display()))
        })?;
        let doc: Value = serde_json::from_str(&raw)
            .map_err(|e| PyValueError::new_err(format!("Invalid tokenizer.json: {e}")))?;
        let model = doc
            .get("model")
            .ok_or_else(|| PyValueError::new_err("tokenizer.json missing 'model'"))?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| PyValueError::new_err("tokenizer.json missing 'model.vocab'"))?;
        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| PyValueError::new_err("tokenizer.json missing 'model.merges'"))?;

        let mut str_to_id: HashMap<String, u16> = HashMap::with_capacity(vocab_obj.len());
        for (k, v) in vocab_obj {
            let id = v
                .as_u64()
                .ok_or_else(|| PyValueError::new_err("Non-integer vocab ID"))?;
            str_to_id.insert(k.clone(), id as u16);
        }

        let mut merges: Vec<(u16, u16)> = Vec::with_capacity(merges_arr.len());
        for entry in merges_arr {
            let (left, right) = if let Some(pair) = entry.as_array() {
                if pair.len() != 2 {
                    return Err(PyValueError::new_err("Invalid merge array entry"));
                }
                (
                    pair[0].as_str().ok_or_else(|| PyValueError::new_err("Invalid merge token"))?,
                    pair[1].as_str().ok_or_else(|| PyValueError::new_err("Invalid merge token"))?,
                )
            } else if let Some(s) = entry.as_str() {
                s.split_once(' ')
                    .ok_or_else(|| PyValueError::new_err("Invalid string merge entry"))?
            } else {
                return Err(PyValueError::new_err("Unsupported merge entry type"));
            };
            let a = *str_to_id
                .get(left)
                .ok_or_else(|| PyValueError::new_err(format!("Unknown merge token: {left}")))?;
            let b = *str_to_id
                .get(right)
                .ok_or_else(|| PyValueError::new_err(format!("Unknown merge token: {right}")))?;
            merges.push((a, b));
        }

        let target_vocab = vocab_obj.len().max(MERGE_OFFSET + merges.len());
        Self::from_merges(target_vocab, merges)
    }
}

fn count_pretokens_in_text(
    text: &str,
    pretok_re: &Regex,
    special_re: &Regex,
    counts: &mut FxHashMap<Vec<u8>, u64>,
) {
    if text.is_empty() {
        return;
    }
    if text.contains("<|") {
        let mut pos = 0usize;
        for m in special_re.find_iter(text) {
            if m.start() > pos {
                for pm in pretok_re.find_iter(&text[pos..m.start()]) {
                    let b = pm.as_str().as_bytes();
                    if b.len() >= 2 {
                        *counts.entry(b.to_vec()).or_insert(0) += 1;
                    }
                }
            }
            pos = m.end();
        }
        if pos < text.len() {
            for pm in pretok_re.find_iter(&text[pos..]) {
                let b = pm.as_str().as_bytes();
                if b.len() >= 2 {
                    *counts.entry(b.to_vec()).or_insert(0) += 1;
                }
            }
        }
    } else {
        for pm in pretok_re.find_iter(text) {
            let b = pm.as_str().as_bytes();
            if b.len() >= 2 {
                *counts.entry(b.to_vec()).or_insert(0) += 1;
            }
        }
    }
}

fn count_pretokens_from_files(paths: &[String]) -> PyResult<Vec<(Vec<u8>, u64)>> {
    let pretok_re = build_pretokenize_regex();
    let special_re = build_special_regex();

    let mut chunks: Vec<String> = Vec::new();
    const CHUNK_TARGET_BYTES: usize = 2 * 1024 * 1024;
    for path_str in paths {
        let path = Path::new(path_str);
        let file = File::open(path)
            .map_err(|e| PyIOError::new_err(format!("Failed opening {path_str}: {e}")))?;
        let mut reader = BufReader::with_capacity(1024 * 1024, file);
        let mut buf = String::with_capacity(CHUNK_TARGET_BYTES + 65_536);
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| PyIOError::new_err(format!("Failed reading {path_str}: {e}")))?;
            if n == 0 {
                break;
            }
            buf.push_str(&line);
            if buf.len() >= CHUNK_TARGET_BYTES {
                chunks.push(std::mem::take(&mut buf));
                buf.reserve(CHUNK_TARGET_BYTES + 65_536);
            }
        }
        if !buf.is_empty() {
            chunks.push(buf);
        }
    }

    let partial_maps: Vec<FxHashMap<Vec<u8>, u64>> = chunks
        .par_iter()
        .map(|chunk| {
            let mut local: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
            count_pretokens_in_text(chunk, &pretok_re, &special_re, &mut local);
            local
        })
        .collect();

    let mut global_counts: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    for map in partial_maps {
        for (k, v) in map {
            *global_counts.entry(k).or_insert(0) += v;
        }
    }
    Ok(global_counts.into_iter().collect())
}

#[pyfunction]
#[pyo3(signature = (paths, vocab_size=8192, min_frequency=2))]
fn train_from_files(
    py: Python<'_>,
    paths: Vec<String>,
    vocab_size: usize,
    min_frequency: u64,
) -> PyResult<LaughTokenizer> {
    if paths.is_empty() {
        return Err(PyValueError::new_err("paths cannot be empty"));
    }
    if vocab_size < MERGE_OFFSET || vocab_size > 65_536 {
        return Err(PyValueError::new_err(format!(
            "vocab_size must be in [{MERGE_OFFSET}, 65536], got {vocab_size}"
        )));
    }
    let min_freq = min_frequency.max(1) as i64;

    let (merges, top_pretokens) = py.allow_threads(|| -> PyResult<(Vec<(u16, u16)>, Vec<Vec<u8>>)> {
        let mut word_counts = count_pretokens_from_files(&paths)?;
        word_counts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top_pretokens: Vec<Vec<u8>> = word_counts
            .iter()
            .filter(|(bytes, _)| bytes.len() >= 2)
            .take(STATIC_CACHE_LIMIT)
            .map(|(bytes, _)| bytes.clone())
            .collect();

        let mut words: Vec<WordEntry> = word_counts
            .into_iter()
            .filter_map(|(bytes, count)| {
                if bytes.len() < 2 {
                    None
                } else {
                    Some(WordEntry {
                        tokens: bytes.into_iter().map(|b| BYTE_OFFSET as u16 + b as u16).collect(),
                        count,
                    })
                }
            })
            .collect();

        // Build initial pair counts + inverted word index in parallel
        let initial_chunks: Vec<(FxHashMap<(u16, u16), i64>, FxHashMap<(u16, u16), Vec<usize>>)> =
            words
                .par_chunks(4096)
                .enumerate()
                .map(|(chunk_idx, slice)| {
                    let base = chunk_idx * 4096;
                    let mut p_counts: FxHashMap<(u16, u16), i64> = FxHashMap::default();
                    let mut p_where: FxHashMap<(u16, u16), Vec<usize>> = FxHashMap::default();
                    for (local_i, entry) in slice.iter().enumerate() {
                        let w_idx = base + local_i;
                        let c = entry.count as i64;
                        let mut seen = FxHashSet::default();
                        for pair in entry.tokens.windows(2) {
                            let key = (pair[0], pair[1]);
                            *p_counts.entry(key).or_insert(0) += c;
                            if seen.insert(key) {
                                p_where.entry(key).or_default().push(w_idx);
                            }
                        }
                    }
                    (p_counts, p_where)
                })
                .collect();

        let mut pair_counts: FxHashMap<(u16, u16), i64> = FxHashMap::default();
        let mut where_to_update: FxHashMap<(u16, u16), Vec<usize>> = FxHashMap::default();
        for (p_counts, p_where) in initial_chunks {
            for (k, v) in p_counts {
                *pair_counts.entry(k).or_insert(0) += v;
            }
            for (k, mut idxs) in p_where {
                where_to_update.entry(k).or_default().append(&mut idxs);
            }
        }

        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(pair_counts.len());
        for (&pair, &count) in &pair_counts {
            if count >= min_freq {
                heap.push(HeapEntry { count, pair });
            }
        }

        let target_merges = vocab_size - MERGE_OFFSET;
        let mut merges: Vec<(u16, u16)> = Vec::with_capacity(target_merges);

        while merges.len() < target_merges {
            let best = loop {
                match heap.pop() {
                    Some(entry) => {
                        let live = pair_counts.get(&entry.pair).copied().unwrap_or(0);
                        if live == entry.count && live >= min_freq {
                            break entry.pair;
                        }
                    }
                    None => break (u16::MAX, u16::MAX),
                }
            };
            if best == (u16::MAX, u16::MAX) {
                break;
            }

            let new_id = (MERGE_OFFSET + merges.len()) as u16;
            merges.push(best);

            let affected = where_to_update.remove(&best).unwrap_or_default();
            let mut modified_pairs: FxHashSet<(u16, u16)> = FxHashSet::default();
            let mut seen_words: FxHashSet<usize> = FxHashSet::default();

            for w_idx in affected {
                if !seen_words.insert(w_idx) {
                    continue;
                }
                let entry = &mut words[w_idx];
                if entry.tokens.len() < 2 {
                    continue;
                }
                let contains_best = entry
                    .tokens
                    .windows(2)
                    .any(|w| w[0] == best.0 && w[1] == best.1);
                if !contains_best {
                    continue;
                }

                let c = entry.count as i64;
                for w in entry.tokens.windows(2) {
                    let key = (w[0], w[1]);
                    if let Some(cnt) = pair_counts.get_mut(&key) {
                        *cnt -= c;
                    }
                    modified_pairs.insert(key);
                }

                apply_merge_to_tokens(&mut entry.tokens, best.0, best.1, new_id);

                let mut added_to_word: FxHashSet<(u16, u16)> = FxHashSet::default();
                for w in entry.tokens.windows(2) {
                    let key = (w[0], w[1]);
                    *pair_counts.entry(key).or_insert(0) += c;
                    modified_pairs.insert(key);
                    if added_to_word.insert(key) {
                        where_to_update.entry(key).or_default().push(w_idx);
                    }
                }
            }

            pair_counts.remove(&best);
            for pair in modified_pairs {
                if pair == best {
                    continue;
                }
                if let Some(&cnt) = pair_counts.get(&pair) {
                    if cnt >= min_freq {
                        heap.push(HeapEntry { count: cnt, pair });
                    }
                }
            }
        }

        Ok((merges, top_pretokens))
    })?;

    let mut tok = LaughTokenizer::from_merges(vocab_size, merges)?;
    py.allow_threads(|| tok.warm_static_cache(&top_pretokens));
    Ok(tok)
}

#[pymodule]
fn laugh_tok(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("DEFAULT_VOCAB_SIZE", DEFAULT_VOCAB_SIZE)?;
    m.add("BYTE_OFFSET", BYTE_OFFSET)?;
    m.add("MERGE_OFFSET", MERGE_OFFSET)?;
    m.add("PRETOKENIZE_PATTERN", PRETOKENIZE_PATTERN)?;
    m.add("RESERVED_SPECIAL_TOKENS", RESERVED_SPECIAL_TOKENS.to_vec())?;
    m.add_class::<LaughTokenizer>()?;
    m.add_function(wrap_pyfunction!(train_from_files, m)?)?;
    Ok(())
}
