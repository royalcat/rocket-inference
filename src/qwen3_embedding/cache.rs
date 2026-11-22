//! Qwen3-Embedding adapter over the family-agnostic disk K/V cache
//! (`src/util/kv_cache.rs`).
//!
//! Unlike Clef there is no final-hidden section: a qwen3 block payload is exactly
//! `2 * layers` K/V tensors (layer-major, K then V), each
//! `BLOCK_TOKENS * num_key_value_heads * head_dim` f32 values. All three attention
//! paths (fused CPU, blocked CPU and the NPU) read the same post-RoPE K/V and
//! prepend them to the suffix's own keys, so a cached pass recomputes only the
//! suffix rows.

use std::path::Path;

use crate::cli::ResolvedLoad;
use crate::qwen3_embedding::model::Qwen3Config;
use crate::util::kv_cache::{self as store, BLOCK_TOKENS, Layout, Section};

/// `2 * layers` sections, layer-major K then V. No hidden section: qwen3 pools the
/// last token directly from the backbone output.
pub fn layout(cfg: &Qwen3Config) -> Layout {
    let kv = BLOCK_TOKENS
        .checked_mul(cfg.num_key_value_heads)
        .and_then(|n| n.checked_mul(cfg.head_dim))
        .and_then(|n| n.checked_mul(4))
        .expect("qwen3 KV section size overflow");
    let mut sections = Vec::with_capacity(2 * cfg.num_hidden_layers);
    let mut offset = 0usize;
    for _ in 0..cfg.num_hidden_layers {
        sections.push(Section { offset, bytes: kv });
        offset += kv;
        sections.push(Section { offset, bytes: kv });
        offset += kv;
    }
    Layout::new(offset, sections).expect("a qwen3 config yields a valid layout")
}

/// Namespace discriminator: anything that changes the numerics or the placement
/// must not share cached K/V with another run.
pub fn variant(load: &ResolvedLoad, cfg: &Qwen3Config) -> String {
    format!(
        "qwen3/{:?}/q{}/{:?}/{:?}/{:?}/c{}/kb{}/nt{}/L{}K{}D{}H{}",
        load.dtype,
        load.quant_q8 as u8,
        load.placement.text,
        load.placement.text_attn,
        load.attn_kernel,
        load.chunk,
        load.key_block,
        load.npu_threads,
        cfg.num_hidden_layers,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.num_attention_heads,
    )
}

/// A cache failure is a warning: the model still serves uncached.
fn warn_kv(why: &str) {
    let line = format!("kv cache: disabled ({why}); serving without a cache");
    eprintln!("{line}");
    tracing::warn!("{line}");
}

/// Open the prefix cache for `model_dir`. Never fails a load: a locked, corrupt
/// or over-budget namespace is reported and the model runs uncached.
pub fn install(
    opts: &store::Options,
    model_dir: &Path,
    cfg: &Qwen3Config,
    variant: &str,
) -> Option<store::KvCache> {
    let fp = match store::model_fingerprint(model_dir, &[]) {
        Ok(fp) => fp,
        Err(e) => {
            warn_kv(&format!("could not fingerprint the checkpoint: {e:#}"));
            return None;
        }
    };
    match store::open(store::Config {
        root: opts.dir.clone(),
        model_fingerprint: fp.clone(),
        variant: variant.to_string(),
        layout: layout(cfg),
        budget_bytes: opts.budget_mb.saturating_mul(1 << 20),
    }) {
        Ok(store::Open::Enabled(cache)) => {
            let used = cache.summary();
            let budget = if cache.budget_bytes() == 0 {
                "unlimited".to_string()
            } else {
                format!("{} MiB", cache.budget_bytes() >> 20)
            };
            let line = format!(
                "kv cache: {} fingerprint={} variant={} budget={} chains={} used={:.1} MiB",
                cache.dir().display(),
                &fp[..fp.len().min(8)],
                variant,
                budget,
                used.chains,
                used.bytes as f64 / (1u64 << 20) as f64,
            );
            eprintln!("{line}");
            tracing::info!("{line}");
            Some(cache)
        }
        Ok(store::Open::Disabled(why)) => {
            warn_kv(&why);
            None
        }
        Err(e) => {
            warn_kv(&format!("{e:#}"));
            None
        }
    }
}

/// Per-pass cache accounting, accumulated across the inputs of one server request.
#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    pub hit_rows: usize,
    pub computed_rows: usize,
    pub captured_rows: usize,
    pub read_bytes: u64,
    pub write_bytes: u64,
}

impl CacheStats {
    pub fn read_mib(&self) -> f64 {
        self.read_bytes as f64 / (1u64 << 20) as f64
    }

    pub fn write_mib(&self) -> f64 {
        self.write_bytes as f64 / (1u64 << 20) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{FlagArgs, LoadArgs};
    use crate::family::Family;
    use std::path::PathBuf;

    fn cfg() -> Qwen3Config {
        Qwen3Config {
            vocab_size: 200,
            hidden_size: 64,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            max_position_embeddings: 1024,
        }
    }

    fn load(args: &[&str]) -> ResolvedLoad {
        let strings: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let mut flags = FlagArgs::new(strings.into_iter());
        let a = LoadArgs::parse(&mut flags).unwrap();
        a.resolve(
            PathBuf::from("/tmp/qwen3-cache-variant-test"),
            Family::Qwen3Embed,
        )
        .unwrap()
    }

    #[test]
    fn layout_has_two_kv_sections_per_layer() {
        let l = layout(&cfg());
        let per = BLOCK_TOKENS * 2 * 16 * 4;
        assert_eq!(l.sections().len(), 4);
        assert_eq!(l.payload_bytes(), 4 * per);
        for (i, sec) in l.sections().iter().enumerate() {
            assert_eq!(sec.bytes, per);
            assert_eq!(sec.offset, i * per);
        }
    }

    #[test]
    fn variant_is_stable_and_sensitive_to_numerics_flags() {
        let c = cfg();
        let base = load(&["--model-dir", "/tmp/qwen3-cache-variant-test"]);
        let same = load(&["--model-dir", "/tmp/qwen3-cache-variant-test"]);
        assert_eq!(variant(&base, &c), variant(&same, &c));
        let other = load(&[
            "--model-dir",
            "/tmp/qwen3-cache-variant-test",
            "--chunk",
            "512",
        ]);
        assert_ne!(variant(&base, &c), variant(&other, &c));
        let other = load(&[
            "--model-dir",
            "/tmp/qwen3-cache-variant-test",
            "--attn-kernel",
            "blocked",
        ]);
        assert_ne!(variant(&base, &c), variant(&other, &c));
    }

    #[test]
    fn section_arithmetic_matches_the_generic_layout() {
        let c = cfg();
        assert_eq!(
            layout(&c).sections().len(),
            2 * c.num_hidden_layers,
            "one K and one V section per layer"
        );
        let expect = BLOCK_TOKENS * c.num_key_value_heads * c.head_dim * 4;
        assert_eq!(layout(&c).sections()[0].bytes, expect);
        assert_eq!(
            layout(&c).payload_bytes() / BLOCK_TOKENS,
            2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 4
        );
    }
}
