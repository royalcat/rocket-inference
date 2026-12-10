//! `serve`: load one model for the detected/overridden family and serve every
//! endpoint compatible with it.

use std::path::Path;
use std::time::Duration;

use anyhow::{Result, bail};
use tokenizers::Tokenizer;

use crate::cli::{FlagArgs, LoadArgs, ResolvedLoad};
use crate::commands::{gemma4_load_dtype, resolve};
use crate::decision::load::load_decision_model;
use crate::gemma::embeddinggemma::load as emb2_load;
use crate::gemma::gemma4::loader as gen_loader;
use crate::gemma::inputs;
use crate::qwen3_embedding::load as qwen3_load;
use crate::qwen35_intent::loader as intent_loader;
use crate::qwen35_intent::loader::IntentLoadOptions;
use crate::util::checkpoint::Checkpoint;
use crate::util::device;

use super::Settings;
use super::engine::{
    Capabilities, ClefEngine, DecisionEngine, Emb2Engine, Engine, Family, Gemma4Engine,
    IntentEngine, Qwen3Engine,
};

pub fn run(it: impl Iterator<Item = String>) -> Result<()> {
    let args = Args::parse(FlagArgs::new(it))?;
    let Args {
        load,
        port,
        model_name,
        max_tokens,
        max_new_tokens,
        temperature,
        video_fps,
        video_max_frames,
        delta_chunk,
        batch_window_ms,
        batch_max,
        batch_max_tokens,
        idle_unload,
    } = args;
    let load = resolve(load)?;
    validate(
        &load,
        video_fps,
        video_max_frames,
        delta_chunk,
        [
            ("--batch-window-ms", batch_window_ms.is_some()),
            ("--batch-max", batch_max.is_some()),
            ("--batch-max-tokens", batch_max_tokens.is_some()),
        ],
    )?;
    let batch_defaults = super::BatchSettings::default();
    let batch = super::BatchSettings {
        window_ms: batch_window_ms.unwrap_or(batch_defaults.window_ms),
        max_records: batch_max.unwrap_or(batch_defaults.max_records),
        max_tokens: batch_max_tokens.unwrap_or(batch_defaults.max_tokens),
    };
    let model_dir = load.model_dir.clone();
    let family = load.family;

    let device = device(&load.cpu_backend)?;
    let tokenizer = || -> Result<Tokenizer> {
        crate::util::checkpoint::open_in_dir(&model_dir)?
            .tokenizer()
            .map_err(|e| anyhow::anyhow!("tokenizer: {e:#}"))
    };

    // Per-family defaults for the server-side knobs.
    let (default_max_tokens, default_max_new) = match family {
        Family::Qwen3Embed => (30000, 64),
        Family::Emb2 => (8192, 64),
        Family::Intent => (30000, 256),
        Family::Gemma4 => (30000, 64),
        // One prompt per question; the readout generates nothing. The decision
        // cap is the family's own default (images spend ~900 tokens each; see
        // `commands::decide::MAX_STATE_TOKENS`).
        Family::Decision => (crate::commands::decide::MAX_STATE_TOKENS, 64),
        // One record per request, answered jointly; the cap is per record.
        Family::Clef => (crate::commands::decide::CLEF_MAX_TOKENS, 64),
    };
    let max_tokens = max_tokens.unwrap_or(default_max_tokens);
    let max_new_tokens = max_new_tokens.unwrap_or(default_max_new);
    let temperature = temperature.unwrap_or(0.0);

    let (engine, capabilities) = match family {
        Family::Qwen3Embed => {
            let mut ckpt = crate::util::checkpoint::open_in_dir(&model_dir)?;
            let npu = load.placement.any_npu().then_some(qwen3_load::NpuOpts {
                threads: load.npu_threads,
                text: load.placement.text,
                attn: load.placement.text_attn,
                plan: load.plan,
            });
            let (model, cfg) =
                qwen3_load::load_model(&mut ckpt, load.dtype, load.quant_q8, npu, &device)?;
            let tokenizer = ckpt.tokenizer()?;
            let kv_cache = load.kv_cache.as_ref().and_then(|opts| {
                crate::qwen3_embedding::cache::install(
                    opts,
                    &model_dir,
                    &cfg,
                    &crate::qwen3_embedding::cache::variant(&load, &cfg),
                )
            });
            (
                Engine::Qwen3(Box::new(Qwen3Engine {
                    model,
                    cfg,
                    tokenizer,
                    device,
                    dtype: load.dtype,
                    chunk: load.chunk,
                    key_block: load.key_block,
                    attn_fused: crate::cli::AttnKernel::Fused == load.attn_kernel,
                    max_tokens,
                    kv_cache,
                })),
                Capabilities {
                    embeddings: true,
                    multimodal: false,
                    chat: false,
                    decisions: false,
                },
            )
        }
        Family::Emb2 => {
            let npu = load.placement.any_npu().then_some(emb2_load::NpuOpts {
                threads: load.npu_threads,
                text: load.placement.text,
                attn: load.placement.text_attn,
                vision: load.placement.vision,
                vision_attn: load.placement.vision_attn,
                int8: load.npu_dtype == crate::cli::NpuDtype::Int8,
                i8_group: load.int8_group,
                plan: load.plan,
            });
            let (model, _cfg) = emb2_load::load_model(
                &model_dir,
                load.dtype,
                load.quant_q8,
                npu,
                load.defer_towers,
                &device,
            )?;
            let tokenizer = tokenizer()?;
            let (image_soft_tokens, video_soft_tokens) = inputs::media_soft_tokens(&model_dir);
            (
                Engine::Emb2(Box::new(Emb2Engine {
                    model,
                    tokenizer,
                    device,
                    dtype: load.dtype,
                    model_dir: model_dir.clone(),
                    quant_q8: load.quant_q8,
                    npu_pack: load.placement.vision,
                    plan: load.plan,
                    max_tokens,
                    attn_chunk: load.attn_chunk,
                    vision_attn: load.placement.vision_attn(load.vision_attn_kernel),
                    image_soft_tokens,
                    video_soft_tokens,
                    video_fps: video_fps.unwrap_or(1.0),
                    video_max_frames: video_max_frames.unwrap_or(32),
                    prompts: inputs::task_prompts(&model_dir),
                    tower_use: Default::default(),
                })),
                Capabilities {
                    embeddings: true,
                    multimodal: true,
                    chat: false,
                    decisions: false,
                },
            )
        }
        Family::Intent => {
            let opts = IntentLoadOptions {
                npu: load.placement.text,
                text: load.placement.text,
                decode: load.placement.decode,
                keep_cpu_weights: load.keep_cpu_weights,
                npu_threads: load.npu_threads,
                embed_f16: load.embed_f16,
                embed_int8: load.embed_int8,
                ..IntentLoadOptions::default()
            };
            let loaded = intent_loader::load_for_serving(
                &model_dir,
                &device,
                &opts,
                delta_chunk.unwrap_or(64),
            )?;
            (
                Engine::Intent(Box::new(IntentEngine {
                    model: loaded.model,
                    tokenizer: loaded.tokenizer,
                    stop_ids: loaded.stop_ids,
                    max_tokens,
                })),
                Capabilities {
                    embeddings: false,
                    multimodal: false,
                    chat: true,
                    decisions: false,
                },
            )
        }
        Family::Gemma4 => {
            let dtype = gemma4_load_dtype(&load);
            // `--npu-dtype int8` on a QAT checkpoint packs per-channel int8 during the load.
            let qat_int8 = load.npu_dtype == crate::cli::NpuDtype::Int8;
            if qat_int8 {
                #[cfg(all(feature = "npu", target_arch = "aarch64"))]
                {
                    if !gen_loader::is_qat_checkpoint(&model_dir) {
                        bail!(
                            "--npu-dtype int8 on gemma4 needs a QAT checkpoint (quant_method gemma)"
                        );
                    }
                    gen_loader::set_qat_npu(load.npu_threads, load.plan.on);
                }
            } else if !load.placement.text && gen_loader::is_qat_checkpoint(&model_dir) {
                // QAT weights on the CPU stay packed in the checkpoint mapping.
                gen_loader::set_qat_cpu();
            }
            #[allow(unused_mut)]
            let (mut model, cfg) =
                gen_loader::load_gen_model(&model_dir, dtype, &device, load.defer_towers)?;
            #[cfg(all(feature = "npu", target_arch = "aarch64"))]
            if load.placement.text && !qat_int8 {
                gen_loader::pack_text_for_prefill(
                    &mut model,
                    load.npu_threads,
                    &device,
                    load.keep_cpu_weights,
                    load.placement.decode,
                )?;
            }
            #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
            if load.placement.any_npu() {
                bail!("an NPU placement requires an aarch64 build with `--features npu`");
            }
            let lm_head = gen_loader::build_lm_head(model.text(), dtype.tensor_dtype(), &device);
            let kv_cache = load.kv_cache.as_ref().and_then(|opts| {
                crate::gemma::gemma4::cache::install(
                    opts,
                    &model_dir,
                    model.text().spec(),
                    &crate::gemma::gemma4::cache::variant(&load, model.text().spec(), qat_int8),
                )
            });
            let tokenizer = tokenizer()?;
            let (image_soft_tokens, video_soft_tokens) = inputs::media_soft_tokens(&model_dir);
            (
                Engine::Gemma4(Box::new(Gemma4Engine {
                    model,
                    lm_head,
                    tokenizer,
                    device,
                    kv_cache,
                    model_dir: model_dir.clone(),
                    pad_id: cfg.text_config.pad_token_id.unwrap_or(0),
                    eos: crate::gemma::gemma4::chat::gen_eos(&model_dir),
                    attn_chunk: load.attn_chunk,
                    image_soft_tokens,
                    video_soft_tokens,
                    tower_use: Default::default(),
                })),
                Capabilities {
                    embeddings: false,
                    multimodal: false,
                    chat: true,
                    decisions: false,
                },
            )
        }
        Family::Decision => {
            let opts = IntentLoadOptions {
                npu: load.placement.text,
                text: load.placement.text,
                decode: false,
                // A d3 prompt is always a prefill: no decode stage needs CPU copies.
                keep_cpu_weights: false,
                npu_threads: load.npu_threads,
                embed_f16: load.embed_f16,
                embed_int8: load.embed_int8,
                npu_int8: load.npu_int8(),
                ..IntentLoadOptions::default()
            };
            let model =
                load_decision_model(&model_dir, &device, &opts, max_tokens, load.defer_towers)?;
            (
                Engine::Decision(Box::new(DecisionEngine { model, max_tokens })),
                Capabilities {
                    decisions: true,
                    ..Default::default()
                },
            )
        }
        Family::Clef => {
            let started = std::time::Instant::now();
            let device = if load.placement.text {
                crate::clef::ClefDevice::Npu
            } else {
                crate::clef::ClefDevice::Cpu
            };
            let mut model = crate::clef::ClefModel::load_placed(
                &model_dir,
                crate::clef::pipeline::default_threads(),
                device,
                load.plan,
            )?;
            if let Some(opts) = &load.kv_cache {
                model.install_kv_cache(opts);
            }
            report_clef_load(started.elapsed().as_secs_f64(), &model);
            (
                Engine::Clef(Box::new(ClefEngine { model })),
                Capabilities {
                    decisions: true,
                    ..Default::default()
                },
            )
        }
    };

    if !matches!(family, Family::Clef | Family::Qwen3Embed | Family::Gemma4)
        && load.kv_cache.is_some()
    {
        let why = match family {
            // Both use bidirectional attention: a causal K/V prefix is not reusable.
            Family::Emb2 | Family::Decision => "does not apply (bidirectional attention)",
            Family::Intent => "is not implemented yet (P3)",
            _ => "has no cache implementation yet",
        };
        eprintln!(
            "kv cache: the {} model {why} (ignoring --kv-cache-dir)",
            family.name()
        );
    }
    let model_name = match model_name {
        Some(name) => name,
        // A d3 package declares its served name in MODEL_MANIFEST.json.
        None if family == Family::Decision => {
            crate::decision::load::manifest_model_name(&model_dir)
                .unwrap_or_else(|| dir_name(&model_dir))
        }
        None => dir_name(&model_dir),
    };
    let settings = Settings {
        model_name,
        family,
        capabilities,
        max_tokens,
        max_new_tokens,
        temperature,
        batch,
        idle_unload: Duration::from_secs(idle_unload),
    };
    super::serve(
        &format!("0.0.0.0:{}", port.unwrap_or(8383)),
        engine,
        settings,
    )
}

/// Printed before the log subscriber exists (`serve` installs it later).
fn report_clef_load(seconds: f64, model: &crate::clef::ClefModel) {
    println!(
        "{}",
        crate::clef::pipeline::opened_line(seconds, model.backbone.engine_bo_bytes())
    );
}

fn dir_name(dir: &Path) -> String {
    dir.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "model".to_string())
}

/// Flags as given (unset = use the family default).
#[derive(Default)]
struct Args {
    load: LoadArgs,
    port: Option<u16>,
    model_name: Option<String>,
    max_tokens: Option<usize>,
    max_new_tokens: Option<usize>,
    temperature: Option<f32>,
    video_fps: Option<f64>,
    video_max_frames: Option<usize>,
    delta_chunk: Option<usize>,
    batch_window_ms: Option<u64>,
    batch_max: Option<usize>,
    batch_max_tokens: Option<usize>,
    /// `--unload-idle` seconds (`0` = keep deferred towers resident).
    idle_unload: u64,
}

impl Args {
    fn parse(mut f: FlagArgs) -> Result<Self> {
        let load = LoadArgs::parse(&mut f)?;
        let mut args = Args {
            load,
            ..Default::default()
        };
        if let Some(v) = f.take_parsed("--port")? {
            args.port = Some(v);
        }
        if let Some(v) = f.take("--model-name")? {
            args.model_name = Some(v);
        }
        if let Some(v) = f.take_parsed("--max-tokens")? {
            args.max_tokens = Some(v);
        }
        if let Some(v) = f.take_parsed("--max-new-tokens")? {
            args.max_new_tokens = Some(v);
        }
        if let Some(v) = f.take_parsed("--temperature")? {
            args.temperature = Some(v);
        }
        if let Some(v) = f.take_parsed("--video-fps")? {
            args.video_fps = Some(v);
        }
        if let Some(v) = f.take_parsed("--video-max-frames")? {
            args.video_max_frames = Some(v);
        }
        if let Some(v) = f.take_parsed("--delta-chunk")? {
            args.delta_chunk = Some(v);
        }
        if let Some(v) = f.take_parsed("--batch-window-ms")? {
            args.batch_window_ms = Some(v);
        }
        if let Some(v) = f.take_parsed::<usize>("--batch-max")? {
            if v == 0 {
                bail!("--batch-max must be positive");
            }
            args.batch_max = Some(v);
        }
        if let Some(v) = f.take_parsed::<usize>("--batch-max-tokens")? {
            if v == 0 {
                bail!("--batch-max-tokens must be positive");
            }
            args.batch_max_tokens = Some(v);
        }
        // Deferred (lazily loaded) towers idle longer than this are dropped;
        // the next request of that modality loads the half again. `0` keeps
        // them resident (the pre-unload behaviour).
        let env = std::env::var("ROCKET_UNLOAD_IDLE").ok();
        args.idle_unload = unload_idle_secs(f.take_parsed::<u64>("--unload-idle")?, env.as_deref());
        f.finish("serve")?;
        Ok(args)
    }
}

/// Serve-only flags that depend on the detected family.
fn validate(
    load: &ResolvedLoad,
    video_fps: Option<f64>,
    video_max_frames: Option<usize>,
    delta_chunk: Option<usize>,
    batch_flags: [(&str, bool); 3],
) -> Result<()> {
    if video_fps.is_some() && load.family != Family::Emb2 {
        bail!(
            "--video-fps only applies to the embeddinggemma video input \
             (the {} model has no video path)",
            load.family.name()
        );
    }
    if video_max_frames.is_some() && load.family != Family::Emb2 {
        bail!(
            "--video-max-frames only applies to the embeddinggemma video input \
             (the {} model has no video path)",
            load.family.name()
        );
    }
    for (flag, given) in batch_flags {
        if given && load.family != Family::Clef {
            bail!(
                "{flag} only applies to the Clef-Omni model (it batches /v1/systemone records; \
                 the {} model has no batching)",
                load.family.name()
            );
        }
    }
    if delta_chunk.is_some() && load.family != Family::Intent {
        bail!("--delta-chunk only applies to the intent model");
    }
    Ok(())
}

/// Deferred-tower idle timeout in seconds: the flag, else `ROCKET_UNLOAD_IDLE`,
/// else 5 minutes. A `0` from either source disables the unload.
fn unload_idle_secs(flag: Option<u64>, env: Option<&str>) -> u64 {
    flag.or_else(|| env.and_then(|v| v.trim().parse().ok()))
        .unwrap_or(300)
}

#[cfg(test)]
mod tests {
    use super::unload_idle_secs;

    #[test]
    fn the_idle_unload_defaults_to_five_minutes_and_zero_disables_it() {
        assert_eq!(unload_idle_secs(None, None), 300);
        assert_eq!(unload_idle_secs(Some(7), None), 7);
        assert_eq!(unload_idle_secs(Some(0), None), 0);
        // The env fallback only applies when the flag is absent; an explicit
        // flag wins, and a malformed value falls back to the default.
        assert_eq!(unload_idle_secs(None, Some("42")), 42);
        assert_eq!(unload_idle_secs(Some(7), Some("42")), 7);
        assert_eq!(unload_idle_secs(None, Some("nope")), 300);
        assert_eq!(unload_idle_secs(None, Some("0")), 0);
    }
}
