//! Gemma 4 adapter over the family-agnostic disk K/V cache (`src/util/kv_cache.rs`).
//!
//! A block payload is exactly the post-RoPE K/V of every layer that owns its own
//! K/V, in layer order (K then V). KV-shared layers have **no** section: they read
//! the source layer's full-length K/V, so on a warm pass those source tensors are
//! seeded from the source layer's cached K/V (see `GenKv::seed_shared`). Sliding
//! and full layers can have different head dims / KV-head counts, so each section
//! is sized from its own `GenLayerSpec`. There is no final-hidden section: the
//! logits are read from the last computed row of the backbone.
//!
//! Media requests never hit or capture: the soft-token splice makes the prefix
//! position-dependent in ways the token-id chain cannot express.

use std::path::Path;

use crate::cli::ResolvedLoad;
use crate::gemma::gemma4::model::GenSpec;
use crate::util::kv_cache::{self as store, BLOCK_TOKENS, Layout, Section};

/// K-section index for each layer: `Some(k)` means sections `k` (K) and `k + 1`
/// (V); `None` is a KV-shared layer with no cached tensors of its own.
pub fn sections(spec: &GenSpec) -> Vec<Option<usize>> {
    let mut out = Vec::with_capacity(spec.num_layers);
    let mut next = 0usize;
    for ls in &spec.layers {
        if ls.is_kv_shared {
            out.push(None);
        } else {
            out.push(Some(next));
            next += 2;
        }
    }
    out
}

/// The K section of a non-shared layer (V is `+1`); `None` for a shared layer.
pub fn section_of(spec: &GenSpec, layer: usize) -> Option<usize> {
    sections(spec).get(layer).copied().flatten()
}

/// One K and one V section per non-shared layer, sized for that layer's geometry.
pub fn layout(spec: &GenSpec) -> Layout {
    let map = sections(spec);
    let mut sections = Vec::with_capacity(map.len().saturating_mul(2));
    let mut offset = 0usize;
    for (i, ls) in spec.layers.iter().enumerate() {
        if map[i].is_none() {
            continue;
        }
        let bytes = BLOCK_TOKENS
            .checked_mul(ls.n_kv_heads)
            .and_then(|n| n.checked_mul(ls.head_dim))
            .and_then(|n| n.checked_mul(4))
            .expect("gemma4 KV section size overflow");
        sections.push(Section { offset, bytes });
        offset += bytes;
        sections.push(Section { offset, bytes });
        offset += bytes;
    }
    Layout::new(offset, sections).expect("a gemma4 spec yields a valid layout")
}

/// Namespace discriminator: anything that changes the numerics or the placement
/// must not share cached K/V with another run. `qat_int8` is derived from both
/// the checkpoint and `--npu-dtype`: the same flag has no meaning on a plain
/// checkpoint (and packs nothing there).
pub fn variant(load: &ResolvedLoad, spec: &GenSpec, qat_int8: bool) -> String {
    let (sd, skv, fd, fkv) = spec
        .layers
        .iter()
        .fold((0usize, 0usize, 0usize, 0usize), |acc, l| {
            if l.sliding {
                (l.head_dim, l.n_kv_heads, acc.2, acc.3)
            } else {
                (acc.0, acc.1, l.head_dim, l.n_kv_heads)
            }
        });
    let shared = spec.layers.iter().filter(|l| l.is_kv_shared).count();
    format!(
        "gemma4/{:?}/q{}/t{}/d{}/c{}/nt{}/k{}/{:?}/i{}/L{}/sh{}/h{}/w{}/s{}x{}f{}x{}",
        load.dtype,
        load.quant_q8 as u8,
        load.placement.text as u8,
        load.placement.decode as u8,
        load.attn_chunk,
        load.npu_threads,
        load.keep_cpu_weights as u8,
        load.npu_dtype.name(),
        qat_int8 as u8,
        spec.num_layers,
        shared,
        spec.hidden,
        spec.sliding_window,
        sd,
        skv,
        fd,
        fkv,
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
    spec: &GenSpec,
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
        layout: layout(spec),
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

/// Whole-block prefix plan for one generation pass. `p` never consumes the last
/// prompt row (its logits seed the first generated token); a cold pass captures
/// all whole blocks strictly before it. A cache hit never captures in the same
/// pass.
pub fn plan(n: usize, hit_rows: usize, use_cache: bool) -> (usize, usize) {
    if !use_cache {
        return (0, 0);
    }
    let mut p = hit_rows.min(n.saturating_sub(1));
    p -= p % BLOCK_TOKENS;
    let blocks = if p == 0 {
        n.saturating_sub(1) / BLOCK_TOKENS
    } else {
        0
    };
    (p, blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{FlagArgs, LoadArgs};
    use crate::family::Family;
    use crate::gemma::gemma4::model::{GenKv, GenLayerSpec};
    use burn::prelude::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn layer(head_dim: usize, n_kv_heads: usize, kind: usize, shared: bool) -> GenLayerSpec {
        GenLayerSpec {
            head_dim,
            n_heads: 8,
            n_kv_heads,
            sliding: kind == 0,
            type_idx: kind,
            is_kv_shared: shared,
            stores_shared_kv: !shared && kind == 1,
            intermediate: 128,
            rope_theta: 10_000.0,
            rope_partial: 1.0,
            k_eq_v: false,
        }
    }

    /// 4 layers: two sliding (head_dim 64, 2 KV heads), two full (head_dim 128,
    /// 4 KV heads), the last one KV-shared.
    fn spec() -> GenSpec {
        let mut layers = vec![
            layer(64, 2, 0, false),
            layer(64, 2, 0, false),
            layer(128, 4, 1, false),
            layer(128, 4, 1, true),
        ];
        // Only one full layer stores shared K/V in this fixture.
        layers[1].stores_shared_kv = true;
        layers[2].stores_shared_kv = true;
        GenSpec {
            hidden: 256,
            num_layers: 4,
            eps: 1e-6,
            sliding_window: 512,
            ple_dim: 32,
            logit_softcap: None,
            layers,
        }
    }

    fn load(args: &[&str]) -> ResolvedLoad {
        let strings: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let mut flags = FlagArgs::new(strings.into_iter());
        let a = LoadArgs::parse(&mut flags).unwrap();
        a.resolve(
            PathBuf::from("/tmp/gemma4-cache-variant-test"),
            Family::Gemma4,
        )
        .unwrap()
    }

    #[test]
    fn layout_has_two_kv_sections_per_non_shared_layer() {
        let s = spec();
        let map = sections(&s);
        assert_eq!(map, vec![Some(0), Some(2), Some(4), None]);
        assert_eq!(section_of(&s, 3), None);
        assert_eq!(section_of(&s, 2), Some(4));

        let l = layout(&s);
        let sliding = BLOCK_TOKENS * 2 * 64 * 4;
        let full = BLOCK_TOKENS * 4 * 128 * 4;
        let expect = [sliding, sliding, sliding, sliding, full, full];
        assert_eq!(l.sections().len(), 6);
        assert_eq!(l.payload_bytes(), expect.iter().sum::<usize>());
        for (i, sec) in l.sections().iter().enumerate() {
            assert_eq!(sec.bytes, expect[i], "section {i}");
            assert_eq!(sec.offset, expect[..i].iter().sum::<usize>(), "offset {i}");
        }
        // A section's f32 count per block is exactly one layer's K (or V) rows.
        assert_eq!(l.sections()[0].bytes / 4 / BLOCK_TOKENS, 2 * 64);
        assert_eq!(l.sections()[4].bytes / 4 / BLOCK_TOKENS, 4 * 128);
    }

    #[test]
    fn plan_clamps_the_full_hit_and_rounds_down() {
        assert_eq!(plan(64, 0, true), (0, 0));
        assert_eq!(plan(128, 0, true), (0, 0)); // 127 tokens before the last row: no whole block
        assert_eq!(plan(129, 0, true), (0, 1));
        assert_eq!(plan(256, 256, true), (128, 0));
        assert_eq!(plan(300, 256, true), (256, 0));
        assert_eq!(plan(300, 128, true), (128, 0));
        assert_eq!(plan(300, 0, false), (0, 0));
    }

    #[test]
    fn variant_is_stable_and_sensitive_to_numerics_flags() {
        let s = spec();
        let base = load(&["--model-dir", "/tmp/gemma4-cache-variant-test"]);
        let same = load(&["--model-dir", "/tmp/gemma4-cache-variant-test"]);
        assert_eq!(variant(&base, &s, false), variant(&same, &s, false));
        assert_ne!(variant(&base, &s, false), variant(&base, &s, true));
        let other = load(&[
            "--model-dir",
            "/tmp/gemma4-cache-variant-test",
            "--kv-cache-dir",
            "/tmp/other",
        ]);
        assert_eq!(variant(&base, &s, false), variant(&other, &s, false));
        let other = load(&[
            "--model-dir",
            "/tmp/gemma4-cache-variant-test",
            "--device",
            "cpu",
            "--dtype",
            "f16",
        ]);
        assert_ne!(variant(&base, &s, false), variant(&other, &s, false));
        // A geometry change must not reuse another namespace. The variant keys
        // off the last layer of each type, so change that layer's head dim.
        let mut s2 = spec();
        s2.layers[1].head_dim = 128;
        assert_ne!(variant(&base, &s, false), variant(&base, &s2, false));
    }

    #[test]
    fn seed_append_shared_and_truncate() {
        let s = spec();
        let device = Device::default();
        let mut kv = GenKv::new(s.num_layers);
        let tensor = |rows: usize, salt: f32| {
            let n = 2 * rows * 4; // [1, kvh = 2, rows, d = 4]
            let data: Vec<f32> = (0..n).map(|i| salt + i as f32).collect();
            Tensor::<4>::from_data(TensorData::new(data, [1, 2, rows, 4]), &device)
        };
        kv.seed_layer(0, tensor(3, 0.0), tensor(3, 100.0));
        kv.seed_layer(1, tensor(3, 200.0), tensor(3, 300.0));
        kv.seed_shared(&s);
        let (k, v) = kv.shared[0].as_ref().expect("sliding source seeded");
        assert_eq!(k.dims(), [1, 2, 3, 4]);
        assert_eq!(v.dims(), [1, 2, 3, 4]);
        assert!(
            kv.shared[1].is_none(),
            "the full source is layer 2, not seeded"
        );

        // Append one row at layer 0; the prefix survives in front of it.
        kv.append(0, tensor(1, 999.0), tensor(1, 1999.0));
        let (k, _) = kv.layer_kv(0).expect("layer 0 seeded");
        assert_eq!(k.dims(), [1, 2, 4, 4]);
        // Data layout is [head][seq][d]: each head keeps its own prefix then
        // the appended row (cat is along the seq axis, not over the flat data).
        let flat: Vec<f32> = k.clone().into_data().try_to_vec().unwrap();
        let prefix0: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let prefix1: Vec<f32> = (12..24).map(|i| i as f32).collect();
        let added: Vec<f32> = (999..1003).map(|i| i as f32).collect();
        let added1: Vec<f32> = (1003..1007).map(|i| i as f32).collect();
        assert_eq!(flat.len(), 32);
        assert_eq!(&flat[0..12], &prefix0[..]);
        assert_eq!(&flat[12..16], &added[..]);
        assert_eq!(&flat[16..28], &prefix1[..]);
        assert_eq!(&flat[28..32], &added1[..]);

        // A speculative rollback keeps only the seeded prefix.
        kv.truncate(3);
        let (k, _) = kv.layer_kv(0).unwrap();
        assert_eq!(k.dims(), [1, 2, 3, 4]);
        assert_eq!(kv.len, 0); // truncate never grows a fresh cache
    }

    static TMP_N: AtomicU64 = AtomicU64::new(0);

    fn tmp_dir() -> PathBuf {
        let n = TMP_N.fetch_add(1, Ordering::Relaxed);
        let d =
            std::env::temp_dir().join(format!("gemma4-kv-cache-gate-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// End-to-end parity gate: one uncached reference run, one cold capture and
    /// one warm hit must return the same tokens. Needs the QAT E2B checkpoint.
    #[test]
    #[ignore = "loads the QAT E2B checkpoint"]
    fn gemma4_cache_captures_and_reuses_a_prefix() {
        use crate::gemma::gemma4::chat::{GenOptions, generate_with_media};
        use crate::gemma::gemma4::loader::{LoadDtype, build_lm_head, load_gen_model};
        use crate::util::checkpoint::Checkpoint;
        use burn::tensor::DType;

        let dir = Path::new("/mnt/hub/models/gemma-4-E2B-it-qat-mobile");
        if !dir.exists() {
            println!("SKIP: {} is absent", dir.display());
            return;
        }
        let device = Device::default();
        let (model, _cfg) = load_gen_model(dir, LoadDtype::F16, &device, true).unwrap();
        let lm_head = build_lm_head(model.text(), DType::F16, &device);
        let tokenizer = crate::util::checkpoint::open_in_dir(dir)
            .unwrap()
            .tokenizer()
            .unwrap();
        let text = std::fs::read_to_string("data/bench_text.txt")
            .unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(64));
        let mut ids = tokenizer
            .encode(text.as_str(), false)
            .unwrap()
            .get_ids()
            .to_vec();
        ids.truncate(300);
        assert!(
            ids.len() >= 260,
            "need a long prompt, got {} ids",
            ids.len()
        );

        let tmp = tmp_dir();
        let cache = match install(
            &store::Options {
                dir: tmp.clone(),
                budget_mb: 0,
            },
            dir,
            model.text().spec(),
            "gemma4/cache-gate",
        ) {
            Some(c) => c,
            None => {
                println!("SKIP: cache install failed");
                return;
            }
        };
        let opts = GenOptions {
            max_new_tokens: 4,
            greedy: true,
            temperature: 1.0,
            top_k: 64,
            top_p: 0.95,
            eos: vec![],
            collect_top8: true,
        };
        let t = std::time::Instant::now();
        let (out_ref, s_ref) =
            generate_with_media(&model, &lm_head, &ids, None, 0, &opts, 1024, &device, None)
                .unwrap();
        println!(
            "reference: {:?} in {:.1}s",
            out_ref,
            t.elapsed().as_secs_f64()
        );
        assert_eq!(s_ref.cache_hit_rows, 0);
        assert_eq!(s_ref.cache_captured_rows, 0);
        assert_eq!(s_ref.cache_write_mib, 0.0);

        let t = std::time::Instant::now();
        let (out_cold, s_cold) = generate_with_media(
            &model,
            &lm_head,
            &ids,
            None,
            0,
            &opts,
            1024,
            &device,
            Some(&cache),
        )
        .unwrap();
        let captured = cache.match_len(&ids).rows;
        println!(
            "cold: {:?} in {:.1}s (hit {}, captured {}, wrote {:.2} MiB)",
            out_cold,
            t.elapsed().as_secs_f64(),
            s_cold.cache_hit_rows,
            s_cold.cache_captured_rows,
            s_cold.cache_write_mib
        );

        let t = std::time::Instant::now();
        let (out_warm, s_warm) = generate_with_media(
            &model,
            &lm_head,
            &ids,
            None,
            0,
            &opts,
            1024,
            &device,
            Some(&cache),
        )
        .unwrap();
        println!(
            "warm: {:?} in {:.1}s (hit {}, computed {}, read {:.2} MiB)",
            out_warm,
            t.elapsed().as_secs_f64(),
            s_warm.cache_hit_rows,
            ids.len() - s_warm.cache_hit_rows,
            s_warm.cache_read_mib
        );

        assert_eq!(s_cold.cache_hit_rows, 0);
        assert_eq!(s_cold.cache_captured_rows, 256);
        assert_eq!(captured, 256);
        assert_eq!(s_warm.cache_hit_rows, 256);
        assert_eq!(s_warm.cache_captured_rows, 0);
        assert!(s_cold.cache_write_mib > 0.0);
        assert!(s_warm.cache_read_mib > 0.0);
        if out_cold != out_ref || out_warm != out_ref {
            // Do not hide a near-tie: report the first differing position and
            // the top-8 logits (id, logit, margin to the runner-up) of every run.
            for (label, out, top8) in [
                ("ref", &out_ref, &s_ref.top8),
                ("cold", &out_cold, &s_cold.top8),
                ("warm", &out_warm, &s_warm.top8),
            ] {
                let at = out
                    .iter()
                    .zip(&out_ref)
                    .position(|(a, b)| a != b)
                    .unwrap_or(out.len().min(out_ref.len()));
                println!(
                    "{label}: first differing token at {at} (id {:?})",
                    out.get(at)
                );
                for (step, row) in top8.iter().enumerate() {
                    let margin = row
                        .get(0)
                        .zip(row.get(1))
                        .map(|(a, b)| a.1 - b.1)
                        .unwrap_or(f32::NAN);
                    println!("  {label} step {step}: top8 {:?}, margin {margin:.6}", row);
                }
            }
            panic!(
                "token mismatch: ref {:?}, cold {:?}, warm {:?}",
                out_ref, out_cold, out_warm
            );
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
