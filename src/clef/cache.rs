//! Clef-Omni adapter over the family-agnostic disk K/V cache (`src/util/kv_cache.rs`).
//!
//! It keeps the old Clef-facing surface (`Config` with a `Geometry`, `Reader::read_layer`,
//! `Capture::final_hidden`, ...) but delegates storage to the generic format-`f2` store.
//! The only user-visible change is the on-disk namespace: `<root>/kv/f2/...` instead of
//! the old `<root>/clef/f1/...`; old directories are simply ignored.

use std::path::Path;

use anyhow::{Result, bail};

use crate::util::kv_cache::{self as store, Layout, Section};

pub use store::{BLOCK_TOKENS, Hit, Options, Summary, log_enabled};

/// Geometry of one block's payload: `layers` K/V pairs plus the final hidden rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub hidden: usize,
}

impl Geometry {
    fn validate(&self) -> Result<()> {
        if self.layers == 0 || self.kv_heads == 0 || self.head_dim == 0 || self.hidden == 0 {
            bail!(
                "cache geometry must be non-zero (layers={}, kv_heads={}, head_dim={}, hidden={})",
                self.layers,
                self.kv_heads,
                self.head_dim,
                self.hidden
            );
        }
        Ok(())
    }

    fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Section order: for each layer K then V (`BLOCK_TOKENS * kv_heads * head_dim * 4`
    /// bytes each), then the final hidden (`BLOCK_TOKENS * hidden * 4`).
    pub fn layout(&self) -> Layout {
        let kv = BLOCK_TOKENS
            .checked_mul(self.kv_width())
            .and_then(|n| n.checked_mul(4))
            .expect("Clef KV section size overflow");
        let hidden = BLOCK_TOKENS
            .checked_mul(self.hidden)
            .and_then(|n| n.checked_mul(4))
            .expect("Clef hidden section size overflow");
        let mut sections = Vec::with_capacity(2 * self.layers + 1);
        let mut offset = 0usize;
        for _ in 0..self.layers {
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
        Layout::new(offset, sections).expect("a validated Clef geometry yields a valid layout")
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub root: std::path::PathBuf,
    pub model_fingerprint: String,
    pub variant: String,
    pub geometry: Geometry,
    /// 0 = unlimited.
    pub budget_bytes: u64,
}

/// Result of `open`. A held lock disables the cache instead of failing the caller.
pub enum Open {
    Enabled(KvCache),
    Disabled(String),
}

/// Open a Clef cache. A conflicting lock returns `Open::Disabled`.
pub fn open(cfg: Config) -> Result<Open> {
    cfg.geometry.validate()?;
    match store::open(store::Config {
        root: cfg.root,
        model_fingerprint: cfg.model_fingerprint,
        variant: cfg.variant,
        layout: cfg.geometry.layout(),
        budget_bytes: cfg.budget_bytes,
    })? {
        store::Open::Enabled(inner) => Ok(Open::Enabled(KvCache {
            inner,
            geometry: cfg.geometry,
        })),
        store::Open::Disabled(why) => Ok(Open::Disabled(why)),
    }
}

/// An open cache. Cheap to clone; all state lives in the generic store's `Arc`.
#[derive(Clone)]
pub struct KvCache {
    inner: store::KvCache,
    geometry: Geometry,
}

impl KvCache {
    pub fn dir(&self) -> &Path {
        self.inner.dir()
    }

    pub fn geometry(&self) -> Geometry {
        self.geometry
    }

    pub fn budget_bytes(&self) -> u64 {
        self.inner.budget_bytes()
    }

    pub fn summary(&self) -> Summary {
        self.inner.summary()
    }

    pub fn match_len(&self, ids: &[u32]) -> Hit {
        self.inner.match_len(ids)
    }

    pub fn reader(&self, hit: &Hit) -> Result<Reader> {
        Ok(Reader {
            inner: self.inner.reader(hit)?,
            geometry: self.geometry,
        })
    }

    pub fn capture(&self, ids: &[u32], blocks: usize) -> Result<Capture> {
        Ok(Capture {
            inner: self.inner.capture(ids, blocks)?,
            geometry: self.geometry,
        })
    }

    pub fn invalidate(&self, hit: &Hit) {
        self.inner.invalidate(hit)
    }
}

fn read_section(
    reader: &mut store::Reader,
    section: usize,
    dst: &mut [f32],
    need: usize,
) -> Result<()> {
    if dst.len() == need {
        reader.read_f32(section, dst)
    } else {
        let mut exact = vec![0f32; need];
        reader.read_f32(section, &mut exact)?;
        dst[..need].copy_from_slice(&exact);
        Ok(())
    }
}

/// Reader for one pass's cached prefix, with the Clef layer/hidden accessors on top of
/// the generic section reader.
pub struct Reader {
    inner: store::Reader,
    geometry: Geometry,
}

impl Reader {
    pub fn rows(&self) -> usize {
        self.inner.rows()
    }

    /// Fill `k`/`v` with layer `layer`'s prefix K/V, `[rows, kv_heads*head_dim]` each.
    pub fn read_layer(&mut self, layer: usize, k: &mut [f32], v: &mut [f32]) -> Result<()> {
        let g = self.geometry;
        if layer >= g.layers {
            bail!("layer {layer} out of range ({} layers)", g.layers);
        }
        let need = self.rows() * g.kv_width();
        if k.len() < need || v.len() < need {
            bail!(
                "read_layer buffers too short: need {need} f32, got k={} v={}",
                k.len(),
                v.len()
            );
        }
        read_section(&mut self.inner, 2 * layer, k, need)?;
        read_section(&mut self.inner, 2 * layer + 1, v, need)
    }

    /// Fill `out` with the final hidden rows, `[rows, hidden]`.
    pub fn read_final_hidden(&mut self, out: &mut [f32]) -> Result<()> {
        let need = self.rows() * self.geometry.hidden;
        if out.len() < need {
            bail!(
                "read_final_hidden buffer too short: need {need} f32, got {}",
                out.len()
            );
        }
        read_section(&mut self.inner, 2 * self.geometry.layers, out, need)
    }
}

/// Incremental capture of a chain; dropping without `commit` removes the `.part` files.
pub struct Capture {
    inner: store::Capture,
    geometry: Geometry,
}

impl Capture {
    pub fn rows(&self) -> usize {
        self.inner.rows()
    }

    /// Write layer `layer`'s K/V prefix rows. `k`/`v` are `[rows, kv_heads*head_dim]`.
    pub fn layer(&mut self, layer: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let g = self.geometry;
        if layer >= g.layers {
            bail!("layer {layer} out of range ({} layers)", g.layers);
        }
        let need = self.rows() * g.kv_width();
        if k.len() < need || v.len() < need {
            bail!(
                "layer buffers too short: need {need} f32, got k={} v={}",
                k.len(),
                v.len()
            );
        }
        self.inner.write_f32(2 * layer, &k[..need])?;
        self.inner.write_f32(2 * layer + 1, &v[..need])
    }

    /// Write the final hidden rows, `[rows, hidden]`.
    pub fn final_hidden(&mut self, hidden: &[f32]) -> Result<()> {
        let need = self.rows() * self.geometry.hidden;
        if hidden.len() < need {
            bail!(
                "final_hidden buffer too short: need {need} f32, got {}",
                hidden.len()
            );
        }
        self.inner
            .write_f32(2 * self.geometry.layers, &hidden[..need])
    }

    /// Commit the capture. `false` means it exceeded the byte budget.
    pub fn commit(self) -> Result<bool> {
        self.inner.commit()
    }
}
