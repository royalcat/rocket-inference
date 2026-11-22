//! Family-agnostic disk-backed prefix K/V cache (format `f2`).
//!
//! The store knows nothing about any model. A family supplies a [`Layout`]: a fixed
//! per-block payload split into named byte [`Section`]s (offset + length). The store
//! stores, per 128-token block of a prefix, that payload content-addressed by a chained
//! SHA-256 of the token ids — no index, no prompt text on disk — under
//! `<root>/kv/f2/<model-fingerprint>/<variant>/`, with `blocks/<aa>/<bb>/` holding
//! `<hash>.bin`/`.part` files and `chains/<root>.json` registering a chain for
//! eviction/GC only. A `flock(LOCK_EX|LOCK_NB)` on `lock` is held for the cache's
//! lifetime; a second opener is disabled rather than an error.
//!
//! Everything else matches the old Clef-only `f1` store: LRU eviction by chain-root
//! mtime, GC of orphans and `.part` files, CRC-checked headers and payloads, and a
//! budget refusal that returns `Ok(false)` from [`Capture::commit`]. Failures are
//! `anyhow::Error`s; nothing is printed here (the caller reports a disabled cache).

use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

pub const FORMAT_VERSION: u32 = 2;
pub const BLOCK_TOKENS: usize = 128;

const MAGIC: [u8; 4] = *b"KVK2";
/// 64-byte aligned so every per-section slice starts on a cache line.
const HEADER_BYTES: usize = 128;
/// Offsets into the fixed header (all little-endian).
const OFF_MAGIC: usize = 0;
const OFF_FORMAT: usize = 4;
const OFF_HEADER_BYTES: usize = 8;
const OFF_ROWS: usize = 12;
const OFF_BLOCK_INDEX: usize = 16;
const OFF_PAYLOAD_BYTES: usize = 20;
const OFF_PAYLOAD_CRC: usize = 28;
const OFF_LAYOUT_ID: usize = 32;
const OFF_RESERVED: usize = 48;
const OFF_HEADER_CRC: usize = 52;
const OFF_PARENT: usize = 64;
const OFF_SELF: usize = 96;
/// Bytes of the header covered by the header CRC (`[0, OFF_HEADER_CRC)`).
const HEADER_CRC_LEN: usize = OFF_HEADER_CRC;
const F32: usize = 4;
const READ_CHUNK: usize = 64 * 1024;

// -------------------------------------------------------------------------------------
// Layout (supplied by a family)
// -------------------------------------------------------------------------------------

/// One named byte range inside a block payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Section {
    pub offset: usize,
    pub bytes: usize,
}

/// Fixed per-block payload description. The store never interprets a section's bytes;
/// it only copies them to/from `f32` slices at the given offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    payload_bytes: usize,
    sections: Vec<Section>,
}

impl Layout {
    /// Validate that the sections are non-empty, non-overlapping, f32-sized and in range.
    pub fn new(payload_bytes: usize, sections: Vec<Section>) -> Result<Self> {
        if payload_bytes == 0 || sections.is_empty() {
            bail!("KV cache layout needs a non-zero payload and at least one section");
        }
        let mut prev_end = 0usize;
        for (i, s) in sections.iter().enumerate() {
            if s.bytes == 0 || s.bytes % F32 != 0 {
                bail!(
                    "KV cache section {i} has {} bytes (must be a positive multiple of 4)",
                    s.bytes
                );
            }
            let end = s
                .offset
                .checked_add(s.bytes)
                .ok_or_else(|| anyhow::anyhow!("KV cache section {i} offset overflow"))?;
            if end > payload_bytes {
                bail!(
                    "KV cache section {i} spans [{}, {}) outside the {payload_bytes}-byte payload",
                    s.offset,
                    end
                );
            }
            // Sections are expected in payload order; enforce it so overlap is impossible.
            if s.offset < prev_end {
                bail!(
                    "KV cache section {i} at offset {} overlaps the previous section ending at {prev_end}",
                    s.offset
                );
            }
            prev_end = end;
        }
        Ok(Self {
            payload_bytes,
            sections,
        })
    }

    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// Stable hash of the whole description: a namespace committed with one layout must
    /// not be readable with another, even when the payload byte count is unchanged.
    pub fn layout_id(&self) -> u32 {
        let mut h = crc32fast::Hasher::new();
        h.update(&(self.payload_bytes as u64).to_le_bytes());
        for s in &self.sections {
            h.update(&(s.offset as u64).to_le_bytes());
            h.update(&(s.bytes as u64).to_le_bytes());
        }
        h.finalize()
    }

    fn file_bytes(&self) -> usize {
        HEADER_BYTES + self.payload_bytes
    }
}

// -------------------------------------------------------------------------------------
// Public types
// -------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Config {
    pub root: PathBuf,
    pub model_fingerprint: String,
    pub variant: String,
    pub layout: Layout,
    /// 0 = unlimited.
    pub budget_bytes: u64,
}

/// CLI-facing options (`--kv-cache-dir` / `--kv-cache-mb`). `budget_mb == 0` means
/// unlimited; the store turns MiB into bytes with `saturating_mul`.
#[derive(Debug, Clone)]
pub struct Options {
    pub dir: PathBuf,
    pub budget_mb: u64,
}

/// Live namespace usage for the load-time report.
#[derive(Debug, Clone, Copy)]
pub struct Summary {
    pub chains: usize,
    pub bytes: u64,
}

/// Per-pass cache accounting, accumulated across the inputs of one server request.
/// Families own the byte counts; the store never interprets them.
#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub hit_rows: usize,
    pub computed_rows: usize,
    pub captured_rows: usize,
    pub read_bytes: u64,
    pub write_bytes: u64,
}

impl Stats {
    pub fn read_mib(&self) -> f64 {
        self.read_bytes as f64 / (1u64 << 20) as f64
    }

    pub fn write_mib(&self) -> f64 {
        self.write_bytes as f64 / (1u64 << 20) as f64
    }
}

/// Result of `open`. A held lock disables the cache instead of failing the caller.
pub enum Open {
    Enabled(KvCache),
    Disabled(String),
}

/// The longest cached whole-block prefix found by `match_len`. The chain hashes are
/// private: they let `reader` validate each block's parent/self header fields.
#[derive(Debug, Clone)]
pub struct Hit {
    pub blocks: usize,
    pub rows: usize,
    hashes: Vec<[u8; 32]>,
}

/// An open cache. Cheap to clone; all state behind one `Arc`.
#[derive(Clone)]
pub struct KvCache {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for KvCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let used = self.summary();
        f.debug_struct("KvCache")
            .field("dir", &self.inner.ns)
            .field(
                "layout_id",
                &format_args!("{:08x}", self.inner.layout.layout_id()),
            )
            .field("sections", &self.inner.layout.sections().len())
            .field("budget_bytes", &self.inner.budget_bytes)
            .field("chains", &used.chains)
            .field("bytes", &used.bytes)
            .finish()
    }
}

struct Inner {
    ns: PathBuf,
    blocks_dir: PathBuf,
    chains_dir: PathBuf,
    layout: Layout,
    seed: [u8; 32],
    budget_bytes: u64,
    /// Holds the `flock` for the cache's lifetime.
    _lock: File,
    /// Serializes chain registration + eviction metadata (never the block payload I/O).
    gc: Mutex<()>,
}

impl KvCache {
    pub fn dir(&self) -> &Path {
        &self.inner.ns
    }

    /// The layout this namespace was opened with (part of the generic API; Clef does
    /// not need it outside tests).
    #[allow(dead_code)]
    pub fn layout(&self) -> &Layout {
        &self.inner.layout
    }

    /// Configured byte budget (0 = unlimited).
    pub fn budget_bytes(&self) -> u64 {
        self.inner.budget_bytes
    }

    /// Registered chains and unique block bytes currently in this namespace.
    pub fn summary(&self) -> Summary {
        let chains = self.scan_chains(false).unwrap_or_default();
        let bytes = unique_hashes(&chains).len() as u64 * self.inner.layout.file_bytes() as u64;
        Summary {
            chains: chains.len(),
            bytes,
        }
    }

    /// Longest cached whole-block prefix of `ids`. File-existence/stat based: payloads
    /// are not read. Stops at the first missing or wrong-sized block file.
    pub fn match_len(&self, ids: &[u32]) -> Hit {
        let mut hashes = vec![self.inner.seed];
        let mut prev = self.inner.seed;
        let mut blocks = 0usize;
        while (blocks + 1) * BLOCK_TOKENS <= ids.len() {
            let start = blocks * BLOCK_TOKENS;
            let h = next_hash(&prev, &ids[start..start + BLOCK_TOKENS]);
            let path = block_path(&self.inner.blocks_dir, &h);
            match fs::metadata(&path) {
                Ok(m) if m.len() == self.inner.layout.file_bytes() as u64 => {}
                _ => break,
            }
            hashes.push(h);
            prev = hashes[hashes.len() - 1];
            blocks += 1;
        }
        Hit {
            blocks,
            rows: blocks * BLOCK_TOKENS,
            hashes,
        }
    }

    /// Open every block of `hit` once and validate its header + payload CRC.
    pub fn reader(&self, hit: &Hit) -> Result<Reader> {
        if hit.hashes.len() != hit.blocks + 1 {
            bail!(
                "invalid hit: {} blocks but {} hashes",
                hit.blocks,
                hit.hashes.len()
            );
        }
        let layout = &self.inner.layout;
        let payload_bytes = layout.payload_bytes() as u64;
        let layout_id = layout.layout_id();
        let mut files = Vec::with_capacity(hit.blocks);
        for (j, hash) in hit.hashes[1..].iter().enumerate() {
            let file = File::open(block_path(&self.inner.blocks_dir, hash))
                .with_context(|| format!("open cached block {j}"))?;
            let mut header = [0u8; HEADER_BYTES];
            file.read_exact_at(&mut header, 0)
                .with_context(|| format!("read header of cached block {j}"))?;
            let h = parse_header(&header, layout_id)?;
            if h.block_index as usize != j {
                bail!("cached block {j} has block index {}", h.block_index);
            }
            if h.parent != hit.hashes[j] {
                bail!("cached block {j} has the wrong parent hash");
            }
            if h.self_hash != *hash {
                bail!("cached block {j} has the wrong self hash");
            }
            if h.payload_bytes != payload_bytes {
                bail!(
                    "cached block {j} payload bytes {} != {}",
                    h.payload_bytes,
                    payload_bytes
                );
            }
            if h.layout_id != layout_id {
                bail!(
                    "cached block {j} layout id {:08x} != {:08x}",
                    h.layout_id,
                    layout_id
                );
            }
            let crc = payload_crc(&file, payload_bytes)
                .with_context(|| format!("read payload of cached block {j}"))?;
            if crc != h.payload_crc {
                bail!(
                    "cached block {j} payload CRC mismatch ({:08x} != {:08x})",
                    crc,
                    h.payload_crc
                );
            }
            files.push(file);
        }
        Ok(Reader {
            inner: Arc::clone(&self.inner),
            files,
            rows: hit.rows,
        })
    }

    /// Start capturing blocks `[0, blocks)` of `ids`. `blocks` must be at least one and
    /// fit in `ids`. Writes go to `.part` files; `commit` renames them into place.
    pub fn capture(&self, ids: &[u32], blocks: usize) -> Result<Capture> {
        if blocks == 0 {
            bail!("capture needs at least one whole block");
        }
        if blocks * BLOCK_TOKENS > ids.len() {
            bail!(
                "capture of {blocks} blocks needs at least {} ids, got {}",
                blocks * BLOCK_TOKENS,
                ids.len()
            );
        }
        let mut hashes = Vec::with_capacity(blocks + 1);
        hashes.push(self.inner.seed);
        let mut writers = Vec::with_capacity(blocks);
        for j in 0..blocks {
            let start = j * BLOCK_TOKENS;
            let h = next_hash(&hashes[j], &ids[start..start + BLOCK_TOKENS]);
            hashes.push(h);
            let path = part_path(&self.inner.blocks_dir, &h);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let file = OpenOptions::new()
                .write(true)
                .read(true)
                .create_new(true)
                .open(&path)
                .with_context(|| format!("create capture part for block {j}"))?;
            // Reserve the full file now so stat() on a stray `.part` sees the right size.
            file.set_len(self.inner.layout.file_bytes() as u64)?;
            writers.push(PartWriter {
                file,
                path,
                hash: h,
            });
        }
        Ok(Capture {
            inner: Arc::clone(&self.inner),
            writers,
            hashes,
            sections_written: vec![false; self.inner.layout.sections().len()],
            committed: false,
        })
    }

    /// Remove chains that reference any block of `hit`, then clean up blocks that are no
    /// longer referenced by a live chain. Used when a pass fails validation.
    pub fn invalidate(&self, hit: &Hit) {
        let _guard = match self.inner.gc.lock() {
            Ok(g) => g,
            Err(_) => return, // poisoned: nothing safe to do
        };
        let doomed: HashSet<&[u8; 32]> = hit.hashes[1..].iter().collect();
        let chains = match self.scan_chains(false) {
            Ok(c) => c,
            Err(_) => return,
        };
        for c in &chains {
            if c.blocks.iter().any(|h| doomed.contains(h)) {
                let _ = fs::remove_file(&c.path);
            }
        }
        let remaining = self.scan_chains(false).unwrap_or_default();
        let _ = self.remove_orphans(&remaining);
    }

    // ---- namespace / lifecycle -------------------------------------------------------

    /// Create the namespace, take the lock, GC, then enforce the budget.
    fn open(cfg: Config) -> Result<Open> {
        let fp = safe_component(&cfg.model_fingerprint);
        let variant = safe_component(&cfg.variant);
        let ns = cfg
            .root
            .join("kv")
            .join(format!("f{}", FORMAT_VERSION))
            .join(fp)
            .join(variant);
        let blocks_dir = ns.join("blocks");
        let chains_dir = ns.join("chains");
        fs::create_dir_all(&blocks_dir)?;
        fs::create_dir_all(&chains_dir)?;

        let lock_path = ns.join("lock");
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        let rc = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            // On Linux EWOULDBLOCK == EAGAIN; EAGAIN covers both here.
            if err.raw_os_error() == Some(libc::EAGAIN) {
                return Ok(Open::Disabled(format!(
                    "K/V cache at {} is locked by another opener",
                    ns.display()
                )));
            }
            return Err(err).with_context(|| format!("flock {}", lock_path.display()));
        }

        let inner = Arc::new(Inner {
            ns,
            blocks_dir,
            chains_dir,
            layout: cfg.layout,
            seed: seed(&cfg.model_fingerprint, &cfg.variant),
            budget_bytes: cfg.budget_bytes,
            _lock: lock,
            gc: Mutex::new(()),
        });
        let cache = KvCache { inner };
        cache.gc_scan()?;
        cache.enforce_budget(None)?;
        Ok(Open::Enabled(cache))
    }

    /// Scan chains, dropping malformed ones and orphan/`.part` files.
    fn gc_scan(&self) -> Result<()> {
        let chains = self.scan_chains(true)?;
        self.remove_orphans(&chains)
    }

    fn scan_chains(&self, cleanup_invalid: bool) -> Result<Vec<ChainMeta>> {
        let mut out = Vec::new();
        let rd = fs::read_dir(&self.inner.chains_dir)?;
        for entry in rd {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                if cleanup_invalid {
                    let _ = fs::remove_file(&path); // stray / .part
                }
                continue;
            }
            match read_chain(&path, &self.inner) {
                Some(meta) => out.push(meta),
                None => {
                    if cleanup_invalid {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Remove every `.bin` not referenced by a live chain and every `.part` file.
    fn remove_orphans(&self, chains: &[ChainMeta]) -> Result<()> {
        let referenced: HashSet<&[u8; 32]> = chains.iter().flat_map(|c| c.blocks.iter()).collect();
        for aa in fs::read_dir(&self.inner.blocks_dir)? {
            let aa = aa?.path();
            if !aa.is_dir() {
                if aa.is_file() {
                    let _ = fs::remove_file(&aa);
                }
                continue;
            }
            for bb in fs::read_dir(&aa)? {
                let bb = bb?.path();
                if !bb.is_dir() {
                    if bb.is_file() {
                        let _ = fs::remove_file(&bb);
                    }
                    continue;
                }
                for f in fs::read_dir(&bb)? {
                    let path = f?.path();
                    let is_bin = path.extension().and_then(|s| s.to_str()) == Some("bin");
                    let keep = is_bin
                        && path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .and_then(parse_hex32)
                            .map(|h| referenced.contains(&h))
                            .unwrap_or(false);
                    if !keep {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
        Ok(())
    }

    fn enforce_budget(&self, protect: Option<&str>) -> Result<()> {
        let _guard = self
            .inner
            .gc
            .lock()
            .map_err(|_| anyhow::anyhow!("KV cache gc mutex poisoned"))?;
        self.enforce_locked(protect)
    }

    /// Evict oldest-first (by chain-root mtime) until unique block bytes fit the budget.
    /// The chain named by `protect` is never evicted. Shared blocks survive as long as a
    /// remaining chain references them.
    fn enforce_locked(&self, protect: Option<&str>) -> Result<()> {
        let mut chains = self.scan_chains(false)?;
        chains.sort_by_key(|c| c.mtime);
        if self.inner.budget_bytes != 0 {
            loop {
                let bytes: u64 = unique_hashes(&chains)
                    .into_iter()
                    .map(|_| self.inner.layout.file_bytes() as u64)
                    .sum();
                if bytes <= self.inner.budget_bytes {
                    break;
                }
                let idx = chains.iter().position(|c| Some(c.root.as_str()) != protect);
                match idx {
                    Some(i) => {
                        let _ = fs::remove_file(&chains[i].path);
                        chains.remove(i);
                    }
                    None => break,
                }
            }
        }
        self.remove_orphans(&chains)
    }
}

/// Open a cache. A conflicting lock returns `Open::Disabled`.
pub fn open(cfg: Config) -> Result<Open> {
    KvCache::open(cfg)
}

/// `ROCKET_KV_CACHE_LOG=1` (also `true`) prints one line per cache pass (read,
/// computed and captured rows plus its wall time). Off by default.
pub fn log_enabled() -> bool {
    std::env::var("ROCKET_KV_CACHE_LOG").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// SHA-256 of a checkpoint identity WITHOUT hashing its weights: `config.json`, then
/// each named extra file (a pack's `manifest.json`), then (also) the shard index and
/// the sorted `*.safetensors` / `*.gguf` file names and sizes. Lowercase hex.
pub fn model_fingerprint(dir: &Path, extra_files: &[&str]) -> Result<String> {
    let mut h = Sha256::new();
    h.update(
        fs::read(dir.join("config.json"))
            .context("read config.json for the K/V cache fingerprint")?,
    );
    for name in extra_files {
        h.update(
            fs::read(dir.join(name))
                .with_context(|| format!("read {name} for the K/V cache fingerprint"))?,
        );
    }
    if let Ok(index) = fs::read(dir.join("model.safetensors.index.json")) {
        h.update(&index);
    }
    let mut files: Vec<(String, u64)> = fs::read_dir(dir)
        .context("list the checkpoint directory for the K/V cache fingerprint")?
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            let ext = path.extension()?.to_str()?;
            if ext == "safetensors" || ext == "gguf" {
                Some((
                    path.file_name()?.to_string_lossy().to_string(),
                    e.metadata().ok()?.len(),
                ))
            } else {
                None
            }
        })
        .collect();
    files.sort();
    for (name, bytes) in files {
        h.update(name.as_bytes());
        h.update(b"\0");
        h.update(bytes.to_le_bytes());
    }
    Ok(hex(&h.finalize()))
}

/// Reader for one pass's cached prefix. All block files are opened in `KvCache::reader`.
pub struct Reader {
    inner: Arc<Inner>,
    files: Vec<File>,
    rows: usize,
}

impl Reader {
    pub fn rows(&self) -> usize {
        self.rows
    }

    fn blocks(&self) -> usize {
        self.rows / BLOCK_TOKENS
    }

    /// Gather one section from every cached block, in block order.
    /// `dst.len() == blocks * section.bytes/4`.
    pub fn read_f32(&mut self, section: usize, dst: &mut [f32]) -> Result<()> {
        let sec = self.section(section)?;
        let per = sec.bytes / F32;
        if dst.len() != self.blocks() * per {
            bail!(
                "read_f32 section {section} needs {} f32, got {}",
                self.blocks() * per,
                dst.len()
            );
        }
        let off = HEADER_BYTES + sec.offset;
        for (j, file) in self.files.iter().enumerate() {
            read_f32_at(file, off, &mut dst[j * per..(j + 1) * per])?;
        }
        Ok(())
    }

    /// Read one section of one cached block. `dst.len() == section.bytes/4`.
    /// Part of the generic API for per-block state sections (Clef uses whole-section
    /// reads today).
    #[allow(dead_code)]
    pub fn read_f32_at(&mut self, block: usize, section: usize, dst: &mut [f32]) -> Result<()> {
        let sec = self.section(section)?;
        if block >= self.files.len() {
            bail!("block {block} out of range ({} blocks)", self.files.len());
        }
        if dst.len() * F32 != sec.bytes {
            bail!(
                "read_f32_at section {section} needs {} f32, got {}",
                sec.bytes / F32,
                dst.len()
            );
        }
        read_f32_at(&self.files[block], HEADER_BYTES + sec.offset, dst)
    }

    fn section(&self, section: usize) -> Result<Section> {
        self.inner
            .layout
            .sections()
            .get(section)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("section {section} out of range"))
    }
}

struct PartWriter {
    file: File,
    path: PathBuf,
    hash: [u8; 32],
}

/// Incremental capture of a chain. Dropping without `commit` removes the `.part` files.
pub struct Capture {
    inner: Arc<Inner>,
    writers: Vec<PartWriter>,
    /// `[seed, block0 self, block1 self, ...]`.
    hashes: Vec<[u8; 32]>,
    sections_written: Vec<bool>,
    committed: bool,
}

impl Capture {
    pub fn rows(&self) -> usize {
        self.writers.len() * BLOCK_TOKENS
    }

    fn blocks(&self) -> usize {
        self.writers.len()
    }

    /// Scatter one section across the block `.part` files.
    /// `src.len() == rows * section.bytes/4`.
    pub fn write_f32(&mut self, section: usize, src: &[f32]) -> Result<()> {
        let sec = self.section(section)?;
        let per = sec.bytes / F32;
        if src.len() != self.blocks() * per {
            bail!(
                "write_f32 section {section} needs {} f32, got {}",
                self.blocks() * per,
                src.len()
            );
        }
        let off = HEADER_BYTES + sec.offset;
        for (j, w) in self.writers.iter().enumerate() {
            write_f32_at(&w.file, off, &src[j * per..(j + 1) * per])?;
        }
        self.sections_written[section] = true;
        Ok(())
    }

    /// Write one section of one block. `src.len() == section.bytes/4`.
    /// Part of the generic API for per-block state sections (Clef writes whole sections).
    #[allow(dead_code)]
    pub fn write_f32_at(&mut self, block: usize, section: usize, src: &[f32]) -> Result<()> {
        let sec = self.section(section)?;
        if block >= self.writers.len() {
            bail!("block {block} out of range ({} blocks)", self.writers.len());
        }
        if src.len() * F32 != sec.bytes {
            bail!(
                "write_f32_at section {section} needs {} f32, got {}",
                sec.bytes / F32,
                src.len()
            );
        }
        write_f32_at(&self.writers[block].file, HEADER_BYTES + sec.offset, src)?;
        self.sections_written[section] = true;
        Ok(())
    }

    fn section(&self, section: usize) -> Result<Section> {
        self.inner
            .layout
            .sections()
            .get(section)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("section {section} out of range"))
    }

    /// Finalize headers, rename `.part` -> `.bin`, register the chain, touch LRU and
    /// enforce the budget. Returns `Ok(false)` when a single chain exceeds the budget.
    pub fn commit(mut self) -> Result<bool> {
        if self.sections_written.iter().any(|&b| !b) {
            bail!("incomplete capture: every layout section must be written");
        }
        let payload_bytes = self.inner.layout.payload_bytes() as u64;
        let chain_bytes = self.writers.len() as u64 * self.inner.layout.file_bytes() as u64;
        if self.inner.budget_bytes != 0 && chain_bytes > self.inner.budget_bytes {
            // Drop removes the .part files.
            return Ok(false);
        }

        // Finalize each header while the .part file is still open.
        for (j, w) in self.writers.iter().enumerate() {
            let crc = payload_crc(&w.file, payload_bytes)?;
            let header = make_header(
                &self.inner.layout,
                j as u32,
                &self.hashes[j],
                &self.hashes[j + 1],
                crc,
            );
            w.file.write_all_at(&header, 0)?;
            w.file.sync_all()?;
        }

        let mut renamed: Vec<PathBuf> = Vec::with_capacity(self.writers.len());
        for w in &self.writers {
            let bin = bin_path(&w.path);
            if let Err(e) = fs::rename(&w.path, &bin) {
                for p in &renamed {
                    let _ = fs::remove_file(p);
                }
                return Err(e)
                    .with_context(|| format!("rename block {} into place", w.path.display()));
            }
            renamed.push(bin);
        }

        let root = hex(&self.hashes[self.hashes.len() - 1]);
        let cf = ChainFile {
            root: root.clone(),
            blocks: self.writers.iter().map(|w| hex(&w.hash)).collect(),
            block_count: self.writers.len(),
            bytes: chain_bytes,
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        };
        let chain_path = self.inner.chains_dir.join(format!("{root}.json"));
        let part = self.inner.chains_dir.join(format!("{root}.part"));
        fs::write(&part, serde_json::to_vec(&cf)?)?;
        if let Err(e) = fs::rename(&part, &chain_path) {
            for p in &renamed {
                let _ = fs::remove_file(p);
            }
            return Err(e).context("register chain");
        }
        File::open(&chain_path)?.set_modified(SystemTime::now())?;

        // Protect the chain we just committed from eviction.
        {
            let _guard = self
                .inner
                .gc
                .lock()
                .map_err(|_| anyhow::anyhow!("KV cache gc mutex poisoned"))?;
            // `enforce_locked` does not take the mutex itself; reuse a cache view over
            // the same Arc so a Capture (which has no KvCache field) can call it.
            KvCache {
                inner: Arc::clone(&self.inner),
            }
            .enforce_locked(Some(&root))?;
        }
        self.committed = true;
        Ok(true)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for w in &self.writers {
            let _ = fs::remove_file(&w.path);
        }
    }
}

// -------------------------------------------------------------------------------------
// Header / hashing / path helpers
// -------------------------------------------------------------------------------------

#[derive(Debug)]
struct Header {
    block_index: u32,
    payload_bytes: u64,
    payload_crc: u32,
    layout_id: u32,
    parent: [u8; 32],
    self_hash: [u8; 32],
}

fn make_header(
    layout: &Layout,
    block_index: u32,
    parent: &[u8; 32],
    self_hash: &[u8; 32],
    payload_crc: u32,
) -> [u8; HEADER_BYTES] {
    let mut b = [0u8; HEADER_BYTES];
    b[OFF_MAGIC..OFF_MAGIC + 4].copy_from_slice(&MAGIC);
    put_u32(&mut b, OFF_FORMAT, FORMAT_VERSION);
    put_u32(&mut b, OFF_HEADER_BYTES, HEADER_BYTES as u32);
    put_u32(&mut b, OFF_ROWS, BLOCK_TOKENS as u32);
    put_u32(&mut b, OFF_BLOCK_INDEX, block_index);
    b[OFF_PAYLOAD_BYTES..OFF_PAYLOAD_BYTES + 8]
        .copy_from_slice(&(layout.payload_bytes() as u64).to_le_bytes());
    put_u32(&mut b, OFF_PAYLOAD_CRC, payload_crc);
    put_u32(&mut b, OFF_LAYOUT_ID, layout.layout_id());
    put_u32(&mut b, OFF_RESERVED, 0);
    let crc = crc32fast::hash(&b[..HEADER_CRC_LEN]);
    put_u32(&mut b, OFF_HEADER_CRC, crc);
    b[OFF_PARENT..OFF_PARENT + 32].copy_from_slice(parent);
    b[OFF_SELF..OFF_SELF + 32].copy_from_slice(self_hash);
    b
}

fn parse_header(b: &[u8], layout_id: u32) -> Result<Header> {
    if b.len() < HEADER_BYTES {
        bail!("short block header: {} bytes", b.len());
    }
    if b[OFF_MAGIC..OFF_MAGIC + 4] != MAGIC {
        bail!("bad block magic");
    }
    let crc = crc32fast::hash(&b[..HEADER_CRC_LEN]);
    if get_u32(b, OFF_HEADER_CRC)? != crc {
        bail!("block header CRC mismatch");
    }
    if get_u32(b, OFF_FORMAT)? != FORMAT_VERSION {
        bail!("unsupported block format");
    }
    if get_u32(b, OFF_HEADER_BYTES)? as usize != HEADER_BYTES {
        bail!("unsupported block header size");
    }
    if get_u32(b, OFF_ROWS)? as usize != BLOCK_TOKENS {
        bail!("unsupported block rows");
    }
    if get_u32(b, OFF_LAYOUT_ID)? != layout_id {
        bail!("block layout does not match the cache layout");
    }
    let mut parent = [0u8; 32];
    parent.copy_from_slice(&b[OFF_PARENT..OFF_PARENT + 32]);
    let mut self_hash = [0u8; 32];
    self_hash.copy_from_slice(&b[OFF_SELF..OFF_SELF + 32]);
    Ok(Header {
        block_index: get_u32(b, OFF_BLOCK_INDEX)?,
        payload_bytes: get_u64(b, OFF_PAYLOAD_BYTES)?,
        payload_crc: get_u32(b, OFF_PAYLOAD_CRC)?,
        layout_id: get_u32(b, OFF_LAYOUT_ID)?,
        parent,
        self_hash,
    })
}

fn put_u32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(b: &[u8], off: usize) -> Result<u32> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| anyhow::anyhow!("short header at offset {off}"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn get_u64(b: &[u8], off: usize) -> Result<u64> {
    let s = b
        .get(off..off + 8)
        .ok_or_else(|| anyhow::anyhow!("short header at offset {off}"))?;
    let mut a = [0u8; 8];
    a.copy_from_slice(s);
    Ok(u64::from_le_bytes(a))
}

fn read_f32_at(file: &File, offset: usize, out: &mut [f32]) -> Result<()> {
    // f32 is a plain POD; on any supported target it is little-endian (x86/aarch64).
    let raw =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * F32) };
    file.read_exact_at(raw, offset as u64)?;
    Ok(())
}

fn write_f32_at(file: &File, offset: usize, src: &[f32]) -> Result<()> {
    let raw = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * F32) };
    file.write_all_at(raw, offset as u64)?;
    Ok(())
}

fn payload_crc(file: &File, bytes: u64) -> Result<u32> {
    let mut hasher = crc32fast::Hasher::new();
    let mut buf = [0u8; READ_CHUNK];
    let mut off = HEADER_BYTES as u64;
    let mut left = bytes;
    while left > 0 {
        let n = (left as usize).min(READ_CHUNK);
        file.read_exact_at(&mut buf[..n], off)?;
        hasher.update(&buf[..n]);
        off += n as u64;
        left -= n as u64;
    }
    Ok(hasher.finalize())
}

/// seed = SHA-256(b"kv-cache\0" || format || '\0' || fingerprint || '\0' || variant).
fn seed(model_fingerprint: &str, variant: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"kv-cache\0");
    h.update(FORMAT_VERSION.to_le_bytes());
    h.update(b"\0");
    h.update(model_fingerprint.as_bytes());
    h.update(b"\0");
    h.update(variant.as_bytes());
    to_array(h.finalize())
}

/// h_i = SHA-256(h_{i-1} || ids as little-endian u32).
fn next_hash(prev: &[u8; 32], ids: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(prev);
    for &id in ids {
        h.update(id.to_le_bytes());
    }
    to_array(h.finalize())
}

fn to_array(v: impl AsRef<[u8]>) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(v.as_ref());
    out
}

fn hex(b: &[u8]) -> String {
    use std::fmt::Write;
    b.iter()
        .fold(String::with_capacity(b.len() * 2), |mut s, x| {
            let _ = write!(s, "{x:02x}");
            s
        })
}

fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    let b = s.as_bytes();
    if b.len() != 64 || !b.iter().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = (b[2 * i] as char).to_digit(16)? as u8;
        let lo = (b[2 * i + 1] as char).to_digit(16)? as u8;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn block_path(blocks_dir: &Path, hash: &[u8; 32]) -> PathBuf {
    let h = hex(hash);
    blocks_dir
        .join(&h[0..2])
        .join(&h[2..4])
        .join(format!("{h}.bin"))
}

fn part_path(blocks_dir: &Path, hash: &[u8; 32]) -> PathBuf {
    let h = hex(hash);
    let path = block_path(blocks_dir, hash);
    path.with_file_name(format!("{h}.part"))
}

fn bin_path(part: &Path) -> PathBuf {
    part.with_extension("bin")
}

/// Caller-supplied namespace components become plain directory names; the raw strings
/// still feed the seed, so two different strings never share block hashes even if they
/// sanitize to the same directory.
fn safe_component(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() { "_".to_string() } else { out }
}

// -------------------------------------------------------------------------------------
// Chain registration (eviction / GC only)
// -------------------------------------------------------------------------------------

#[derive(serde::Serialize, serde::Deserialize)]
struct ChainFile {
    root: String,
    blocks: Vec<String>,
    block_count: usize,
    bytes: u64,
    created: u64,
}

struct ChainMeta {
    root: String,
    blocks: Vec<[u8; 32]>,
    #[allow(dead_code)]
    bytes: u64,
    path: PathBuf,
    mtime: SystemTime,
}

fn read_chain(path: &Path, inner: &Inner) -> Option<ChainMeta> {
    let name = path.file_stem()?.to_str()?;
    let raw = fs::read(path).ok()?;
    let cf: ChainFile = serde_json::from_slice(&raw).ok()?;
    if cf.root != name || cf.blocks.is_empty() || cf.block_count != cf.blocks.len() {
        return None;
    }
    if cf.bytes != (cf.blocks.len() as u64) * (inner.layout.file_bytes() as u64) {
        return None;
    }
    let mut blocks = Vec::with_capacity(cf.blocks.len());
    for h in &cf.blocks {
        if h.len() != 64
            || !h
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        {
            return None;
        }
        let arr = parse_hex32(h)?;
        if fs::metadata(block_path(&inner.blocks_dir, &arr))
            .ok()?
            .len()
            != inner.layout.file_bytes() as u64
        {
            return None;
        }
        blocks.push(arr);
    }
    let mtime = fs::metadata(path).ok()?.modified().ok()?;
    Some(ChainMeta {
        root: name.to_string(),
        blocks,
        bytes: cf.bytes,
        path: path.to_path_buf(),
        mtime,
    })
}

fn unique_hashes(chains: &[ChainMeta]) -> HashSet<[u8; 32]> {
    chains
        .iter()
        .flat_map(|c| c.blocks.iter().copied())
        .collect()
}

// -------------------------------------------------------------------------------------
// Unit tests
// -------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static N: AtomicU64 = AtomicU64::new(0);

    fn tmp(tag: &str) -> PathBuf {
        let n = N.fetch_add(1, Ordering::Relaxed);
        let d =
            std::env::temp_dir().join(format!("kv-cache-test-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn cleanup(d: &Path) {
        let _ = fs::remove_dir_all(d);
    }

    /// A Clef-shaped layout: 3 layers of K+V (2 heads * dim 4) plus final hidden (8).
    fn clef_layout() -> Layout {
        let kv = BLOCK_TOKENS * 2 * 4 * F32;
        let hidden = BLOCK_TOKENS * 8 * F32;
        let mut sections = Vec::new();
        let mut offset = 0;
        for _ in 0..3 {
            sections.push(Section { offset, bytes: kv });
            offset += kv;
            sections.push(Section { offset, bytes: kv });
            offset += kv;
        }
        sections.push(Section {
            offset,
            bytes: hidden,
        });
        offset += hidden;
        Layout::new(offset, sections).unwrap()
    }

    fn config(root: &Path, fp: &str, variant: &str, layout: Layout, budget: u64) -> Config {
        Config {
            root: root.to_path_buf(),
            model_fingerprint: fp.to_string(),
            variant: variant.to_string(),
            layout,
            budget_bytes: budget,
        }
    }

    fn enabled(root: &Path, fp: &str, variant: &str, layout: Layout, budget: u64) -> KvCache {
        match open(config(root, fp, variant, layout, budget)).unwrap() {
            Open::Enabled(c) => c,
            Open::Disabled(s) => panic!("unexpected lock conflict: {s}"),
        }
    }

    fn ids(n: usize, base: u32) -> Vec<u32> {
        (0..n).map(|i| base.wrapping_add(i as u32)).collect()
    }

    fn fill(buf: &mut [f32], salt: u32) {
        for (i, x) in buf.iter_mut().enumerate() {
            *x = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(salt) as f32) / 1024.0;
        }
    }

    fn cap_all(cache: &KvCache, id: &[u32], blocks: usize) -> Capture {
        let layout = cache.layout().clone();
        let mut c = cache.capture(id, blocks).unwrap();
        for (s, sec) in layout.sections().iter().enumerate() {
            // One section holds `sec.bytes/4` f32 per block.
            let mut buf = vec![0f32; blocks * (sec.bytes / F32)];
            fill(&mut buf, 100 + s as u32);
            c.write_f32(s, &buf).unwrap();
        }
        c
    }

    fn assert_f32_eq(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "f32 mismatch at {i}");
        }
    }

    // 1. Chain hashing is deterministic and parent-linked; block rounding.
    #[test]
    fn hashing_is_deterministic_and_parent_linked() {
        let s = seed("model", "variant");
        let b0 = ids(BLOCK_TOKENS, 0);
        let b1 = ids(BLOCK_TOKENS, 1000);
        let h1 = next_hash(&s, &b0);
        assert_eq!(h1, next_hash(&s, &b0));
        assert_ne!(h1, next_hash(&s, &ids(BLOCK_TOKENS, 1)));
        let h2 = next_hash(&h1, &b1);
        assert_ne!(h2, h1);
        assert_ne!(h2, next_hash(&s, &b1));

        let d = tmp("hash");
        let cache = enabled(&d, "model", "variant", clef_layout(), 0);
        assert_eq!(cache.match_len(&ids(BLOCK_TOKENS - 1, 0)).blocks, 0);
        assert_eq!(cache.match_len(&ids(BLOCK_TOKENS, 0)).blocks, 0); // nothing captured yet
        drop(cache);
        cleanup(&d);
    }

    // 2. Capture 3 blocks, commit, match_len==3, reader round-trips every section exactly.
    #[test]
    fn capture_and_reader_roundtrip() {
        let d = tmp("roundtrip");
        let layout = clef_layout();
        let cache = enabled(&d, "m", "v", layout.clone(), 0);
        let id = ids(3 * BLOCK_TOKENS, 7);
        let cap = cap_all(&cache, &id, 3);
        assert_eq!(cap.rows(), 384);
        assert!(cap.commit().unwrap());

        let hit = cache.match_len(&id);
        assert_eq!(hit.blocks, 3);
        assert_eq!(hit.rows, 384);
        let mut reader = cache.reader(&hit).unwrap();
        assert_eq!(reader.rows(), 384);
        for (s, sec) in layout.sections().iter().enumerate() {
            let mut out = vec![0f32; 3 * (sec.bytes / F32)];
            reader.read_f32(s, &mut out).unwrap();
            let mut expected = vec![0f32; out.len()];
            fill(&mut expected, 100 + s as u32);
            assert_f32_eq(&out, &expected);
        }
        drop(cache);
        cleanup(&d);
    }

    // 3. A 2-block prefix hits 2 and shares the first 2 block files with the 3-block chain.
    #[test]
    fn prefix_hits_and_shares_blocks() {
        let d = tmp("prefix");
        let cache = enabled(&d, "m", "v", clef_layout(), 0);
        let id = ids(3 * BLOCK_TOKENS, 7);
        cap_all(&cache, &id, 3).commit().unwrap();
        assert_eq!(cache.match_len(&id).blocks, 3);
        assert_eq!(cache.match_len(&id[..2 * BLOCK_TOKENS]).blocks, 2);
        let hit2 = cache.match_len(&id[..2 * BLOCK_TOKENS]);
        assert_eq!(hit2.blocks, 2);
        let mut r = cache.reader(&hit2).unwrap();
        assert_eq!(r.rows(), 256);
        let sec = cache.layout().sections()[0];
        let mut out = vec![0f32; 2 * (sec.bytes / F32)];
        r.read_f32(0, &mut out).unwrap();
        let mut expected = vec![0f32; out.len()];
        fill(&mut expected, 100);
        assert_f32_eq(&out, &expected);
        drop(r); // the Reader holds an Arc<Inner>, and thus the flock
        drop(cache);

        // A fresh opener capturing the prefix writes the very same `.part` paths.
        let cache2 = enabled(&d, "m", "v", clef_layout(), 0);
        let cap = cache2.capture(&id[..2 * BLOCK_TOKENS], 2).unwrap();
        for (j, w) in cap.writers.iter().enumerate() {
            let existing = block_path(&cache2.inner.blocks_dir, &w.hash);
            assert!(existing.exists(), "shared block {j} is missing");
            assert_eq!(w.path, part_path(&cache2.inner.blocks_dir, &w.hash));
        }
        drop(cap); // no commit: no chain added, shared .bin files remain
        assert_eq!(cache2.match_len(&id).blocks, 3);
        drop(cache2);
        cleanup(&d);
    }

    // 4. Drop without commit leaves no .bin/chain; stray .part/orphans are GC'd on open.
    #[test]
    fn drop_capture_cleanup_and_open_gc() {
        let d = tmp("gc");
        {
            let cache = enabled(&d, "m", "v", clef_layout(), 0);
            let cap = cap_all(&cache, &ids(2 * BLOCK_TOKENS, 0), 2);
            drop(cap);
            assert!(!has_any_bin(&cache.inner.blocks_dir));
            assert_eq!(fs::read_dir(&cache.inner.chains_dir).unwrap().count(), 0);
        }
        // Leave a stray .part and an orphan .bin by hand.
        let cache = enabled(&d, "m", "v", clef_layout(), 0);
        let stray_hash = next_hash(&cache.inner.seed, &ids(BLOCK_TOKENS, 999));
        let stray = part_path(&cache.inner.blocks_dir, &stray_hash);
        fs::create_dir_all(stray.parent().unwrap()).unwrap();
        fs::write(&stray, b"junk").unwrap();
        let orphan = block_path(
            &cache.inner.blocks_dir,
            &next_hash(&cache.inner.seed, &ids(BLOCK_TOKENS, 1234)),
        );
        fs::create_dir_all(orphan.parent().unwrap()).unwrap();
        fs::write(&orphan, b"junk").unwrap();
        drop(cache);

        let cache = enabled(&d, "m", "v", clef_layout(), 0); // GC on open
        assert!(!stray.exists());
        assert!(!orphan.exists());
        drop(cache);
        cleanup(&d);
    }

    fn has_any_bin(dir: &Path) -> bool {
        let Ok(rd) = fs::read_dir(dir) else {
            return false;
        };
        for aa in rd.flatten() {
            let a = aa.path();
            if !a.is_dir() {
                continue;
            }
            for bb in fs::read_dir(a).into_iter().flatten().flatten() {
                let b = bb.path();
                if !b.is_dir() {
                    continue;
                }
                for f in fs::read_dir(b).into_iter().flatten().flatten() {
                    if f.path().extension().and_then(|s| s.to_str()) == Some("bin") {
                        return true;
                    }
                }
            }
        }
        false
    }

    // 5. CRC / header corruption: flipping a payload byte makes reader fail.
    #[test]
    fn corrupted_payload_is_rejected() {
        let d = tmp("crc");
        let cache = enabled(&d, "m", "v", clef_layout(), 0);
        let id = ids(2 * BLOCK_TOKENS, 0);
        cap_all(&cache, &id, 2).commit().unwrap();
        let hit = cache.match_len(&id);
        assert_eq!(hit.blocks, 2);
        let h1 = hit.hashes[1];
        let path = block_path(&cache.inner.blocks_dir, &h1);
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let mut byte = [0u8; 1];
        f.read_exact_at(&mut byte, HEADER_BYTES as u64).unwrap();
        byte[0] ^= 0xff;
        f.write_all_at(&byte, HEADER_BYTES as u64).unwrap();
        drop(f);
        assert!(cache.reader(&hit).is_err());
        drop(cache);
        cleanup(&d);
    }

    // 6. A different layout id sees no hit; the stale chain is dropped by GC on reopen.
    #[test]
    fn a_layout_mismatch_is_refused() {
        let d = tmp("layout");
        let cache = enabled(&d, "m", "v", clef_layout(), 0);
        let id = ids(BLOCK_TOKENS, 0);
        cap_all(&cache, &id, 1).commit().unwrap();
        assert_eq!(cache.match_len(&id).blocks, 1);
        drop(cache);

        // Same payload byte count, different section split -> different layout id.
        // `match_len` is stat/size based, so it still reports a candidate; the header's
        // layout id (covered by the header CRC) is what refuses the read.
        let secs = clef_layout().sections().to_vec();
        let mut rebuilt = Vec::new();
        let mut offset = 0;
        let third = secs.len() - 1;
        for (i, s) in secs.iter().enumerate() {
            let bytes = if i == 0 {
                s.bytes / 2
            } else if i == third {
                s.bytes + secs[0].bytes / 2
            } else {
                s.bytes
            };
            rebuilt.push(Section { offset, bytes });
            offset += bytes;
        }
        let same_size = Layout::new(offset, rebuilt).unwrap();
        assert_ne!(same_size.layout_id(), clef_layout().layout_id());
        assert_eq!(same_size.payload_bytes(), clef_layout().payload_bytes());
        let cache2 = enabled(&d, "m", "v", same_size, 0);
        let hit = cache2.match_len(&id);
        assert_eq!(hit.blocks, 1);
        assert!(
            cache2.reader(&hit).is_err(),
            "header layout id must refuse it"
        );
        drop(cache2);

        // A different payload byte count changes the file size: no hit, and the stale
        // chain (whose registered byte count no longer matches) is GC'd on reopen.
        let orig = clef_layout();
        let mut bigger = orig.sections().to_vec();
        let extra = Section {
            offset: orig.payload_bytes(),
            bytes: 64,
        };
        bigger.push(extra);
        let different_size = Layout::new(orig.payload_bytes() + 64, bigger).unwrap();
        let cache3 = enabled(&d, "m", "v", different_size, 0);
        assert_eq!(cache3.match_len(&id).blocks, 0);
        drop(cache3);
        let cache4 = enabled(&d, "m", "v", clef_layout(), 0);
        assert_eq!(cache4.match_len(&id).blocks, 0);
        drop(cache4);
        cleanup(&d);
    }

    // 7. Different fingerprint or variant sees no hit.
    #[test]
    fn fingerprint_and_variant_isolate_namespaces() {
        let d = tmp("fp");
        let cache = enabled(&d, "m", "v", clef_layout(), 0);
        let id = ids(BLOCK_TOKENS, 0);
        cap_all(&cache, &id, 1).commit().unwrap();
        assert_eq!(cache.match_len(&id).blocks, 1);
        let dir = cache.dir().to_path_buf();
        drop(cache);

        let other = enabled(&d, "m2", "v", clef_layout(), 0);
        assert_eq!(other.match_len(&id).blocks, 0);
        assert_ne!(other.dir(), dir);
        drop(other);
        let other = enabled(&d, "m", "v2", clef_layout(), 0);
        assert_eq!(other.match_len(&id).blocks, 0);
        assert_ne!(other.dir(), dir);
        drop(other);
        cleanup(&d);
    }

    // 8. Eviction: LRU chain gone, shared blocks of live chains survive, just-committed
    // chain is never evicted.
    #[test]
    fn budget_evicts_loldest_and_keeps_shared_blocks() {
        let d = tmp("evict");
        let layout = clef_layout();
        let per_chain = 3 * layout.file_bytes() as u64;
        let budget = 2 * per_chain + 4096;

        let cache = enabled(&d, "m", "v", layout, budget);
        // Chain A: 3 blocks, base 1000. Chain B: 2 shared blocks (base 2000) + 1 tail 5000.
        cap_all(&cache, &ids(3 * BLOCK_TOKENS, 1000), 3)
            .commit()
            .unwrap();
        let mut b = ids(2 * BLOCK_TOKENS, 2000);
        b.extend(ids(BLOCK_TOKENS, 5000));
        cap_all(&cache, &b, 3).commit().unwrap();

        // Make A the oldest by touching its chain file into the past.
        let chains: Vec<_> = fs::read_dir(&cache.inner.chains_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        assert_eq!(chains.len(), 2);
        // Find A's chain via its block hash list.
        let a_hash = hex(&next_hash(&cache.inner.seed, &ids(BLOCK_TOKENS, 1000)));
        let a_path = chains
            .iter()
            .find(|p| {
                let raw = fs::read(p).unwrap();
                let cf: ChainFile = serde_json::from_slice(&raw).unwrap();
                cf.blocks.first() == Some(&a_hash)
            })
            .unwrap();
        File::open(a_path)
            .unwrap()
            .set_modified(UNIX_EPOCH + std::time::Duration::from_secs(1))
            .unwrap();

        // Chain C: 2 shared blocks with B + a different tail 6000.
        let mut c = ids(2 * BLOCK_TOKENS, 2000);
        c.extend(ids(BLOCK_TOKENS, 6000));
        assert!(cap_all(&cache, &c, 3).commit().unwrap());

        // A was the oldest and is gone; B and C survive (including their shared blocks).
        assert_eq!(cache.match_len(&ids(3 * BLOCK_TOKENS, 1000)).blocks, 0);
        assert_eq!(cache.match_len(&b).blocks, 3);
        assert_eq!(cache.match_len(&c).blocks, 3);
        let shared = next_hash(
            &next_hash(&cache.inner.seed, &ids(BLOCK_TOKENS, 2000)),
            &ids(BLOCK_TOKENS, 2000 + BLOCK_TOKENS as u32),
        );
        assert!(block_path(&cache.inner.blocks_dir, &shared).exists());
        drop(cache);
        cleanup(&d);
    }

    // 9. Fewer than 128 ids -> no hit; capture(.., 0) errors.
    #[test]
    fn short_inputs_and_zero_blocks() {
        let d = tmp("short");
        let cache = enabled(&d, "m", "v", clef_layout(), 0);
        assert_eq!(cache.match_len(&ids(127, 0)).blocks, 0);
        assert_eq!(cache.match_len(&[]).blocks, 0);
        assert!(cache.capture(&ids(128, 0), 0).is_err());
        assert!(cache.capture(&ids(10, 0), 1).is_err());
        drop(cache);
        cleanup(&d);
    }

    // 10. Second open is Disabled; works after the first is dropped.
    #[test]
    fn exclusive_lock_and_reopen() {
        let d = tmp("lock");
        let first = enabled(&d, "m", "v", clef_layout(), 0);
        match open(config(&d, "m", "v", clef_layout(), 0)).unwrap() {
            Open::Disabled(msg) => assert!(msg.contains("locked")),
            Open::Enabled(_) => panic!("second opener should be disabled"),
        }
        drop(first);
        match open(config(&d, "m", "v", clef_layout(), 0)).unwrap() {
            Open::Enabled(_) => {}
            Open::Disabled(msg) => panic!("reopen after drop should work: {msg}"),
        }
        cleanup(&d);
    }

    // 11. summary() counts chains and deduplicates shared block bytes.
    #[test]
    fn summary_counts_chains_and_unique_blocks() {
        let d = tmp("summary");
        let layout = clef_layout();
        let cache = enabled(&d, "m", "v", layout.clone(), 0);
        let empty = cache.summary();
        assert_eq!((empty.chains, empty.bytes), (0, 0));
        assert_eq!(cache.budget_bytes(), 0);

        let a = ids(3 * BLOCK_TOKENS, 7);
        cap_all(&cache, &a, 3).commit().unwrap();
        let one = cache.summary();
        assert_eq!(one.chains, 1);
        assert_eq!(one.bytes, 3 * layout.file_bytes() as u64);

        // A shorter chain that shares the first two blocks adds a chain but no bytes.
        cap_all(&cache, &a[..2 * BLOCK_TOKENS], 2).commit().unwrap();
        let two = cache.summary();
        assert_eq!(two.chains, 2);
        assert_eq!(two.bytes, one.bytes);
        let dir = cache.dir().to_string_lossy().to_string();
        assert!(dir.contains("kv/f2"), "unexpected namespace: {dir}");
        drop(cache);
        cleanup(&d);
    }

    #[test]
    fn invalidate_removes_chains_sharing_a_block() {
        let d = tmp("invalidate");
        let cache = enabled(&d, "m", "v", clef_layout(), 0);
        let mut a = ids(2 * BLOCK_TOKENS, 2000);
        a.extend(ids(BLOCK_TOKENS, 7000));
        let mut b = ids(2 * BLOCK_TOKENS, 2000);
        b.extend(ids(BLOCK_TOKENS, 8000));
        cap_all(&cache, &a, 3).commit().unwrap();
        cap_all(&cache, &b, 3).commit().unwrap();
        let hit = cache.match_len(&a);
        assert_eq!(hit.blocks, 3);
        cache.invalidate(&hit);
        assert_eq!(cache.match_len(&a).blocks, 0);
        assert_eq!(cache.match_len(&b).blocks, 0);
        drop(cache);
        cleanup(&d);
    }

    // Two variable-size sections at non-trivial offsets: write/read one block directly
    // and read all of them in block order.
    #[test]
    fn sections_round_trip_at_random_offsets() {
        let d = tmp("sections");
        let sec_a = Section {
            offset: 64,
            bytes: BLOCK_TOKENS * 3 * F32,
        };
        let sec_b = Section {
            offset: 64 + sec_a.bytes + 32,
            bytes: BLOCK_TOKENS * 5 * F32,
        };
        let payload = sec_b.offset + sec_b.bytes + 16;
        let layout = Layout::new(payload, vec![sec_a, sec_b]).unwrap();
        let cache = enabled(&d, "m", "v", layout, 0);
        let id = ids(3 * BLOCK_TOKENS, 11);

        let mut cap = cache.capture(&id, 3).unwrap();
        let mut a = vec![0f32; 3 * (sec_a.bytes / F32)];
        let mut b = vec![0f32; 3 * (sec_b.bytes / F32)];
        fill(&mut a, 41);
        fill(&mut b, 42);
        cap.write_f32(0, &a).unwrap();
        cap.write_f32(1, &b).unwrap();
        // Overwrite block 1 of section 0 with a distinct pattern.
        let mut one = vec![0f32; sec_a.bytes / F32];
        fill(&mut one, 99);
        cap.write_f32_at(1, 0, &one).unwrap();
        a[sec_a.bytes / F32..2 * (sec_a.bytes / F32)].copy_from_slice(&one);
        assert!(cap.commit().unwrap());

        let hit = cache.match_len(&id);
        assert_eq!(hit.blocks, 3);
        let mut r = cache.reader(&hit).unwrap();
        let mut got_a = vec![0f32; a.len()];
        let mut got_b = vec![0f32; b.len()];
        r.read_f32(0, &mut got_a).unwrap();
        r.read_f32(1, &mut got_b).unwrap();
        assert_f32_eq(&got_a, &a);
        assert_f32_eq(&got_b, &b);

        let mut one_back = vec![0f32; one.len()];
        r.read_f32_at(1, 0, &mut one_back).unwrap();
        assert_f32_eq(&one_back, &one);
        drop(r);
        drop(cache);
        cleanup(&d);
    }

    #[test]
    fn layout_validation_refuses_bad_sections() {
        assert!(Layout::new(0, vec![]).is_err());
        assert!(Layout::new(16, vec![]).is_err());
        assert!(
            Layout::new(
                15,
                vec![Section {
                    offset: 0,
                    bytes: 16
                }]
            )
            .is_err()
        );
        assert!(
            Layout::new(
                16,
                vec![Section {
                    offset: 0,
                    bytes: 3
                }]
            )
            .is_err()
        );
        assert!(
            Layout::new(
                16,
                vec![Section {
                    offset: 8,
                    bytes: 16
                }]
            )
            .is_err()
        );
        assert!(
            Layout::new(
                16,
                vec![
                    Section {
                        offset: 0,
                        bytes: 8
                    },
                    Section {
                        offset: 4,
                        bytes: 8
                    },
                ]
            )
            .is_err()
        );
        assert!(
            Layout::new(
                16,
                vec![
                    Section {
                        offset: 0,
                        bytes: 8
                    },
                    Section {
                        offset: 8,
                        bytes: 8
                    },
                ]
            )
            .is_ok()
        );
    }
}
