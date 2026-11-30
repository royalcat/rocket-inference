//! EmbeddingGemma 2 model loading: f32 weights, Q8 low-RAM (`--quant q8`) and
//! NPU text-backbone packing (`--npu`).

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use burn::prelude::*;
use burn::tensor::DType;
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
use burn::tensor::TensorData;
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
use burn_store::burn_pack::Shape;
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{ModuleAdapter, ModuleContext, PyTorchToBurnAdapter, bridge};
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
use std::sync::{Arc, Mutex};

use crate::gemma::config::Emb2Config;
use crate::gemma::embeddinggemma::model::{AudioTowers, Emb2Model, VisionTowers};
use crate::server::telemetry;
use crate::util::checkpoint::{AnyCheckpoint, Checkpoint};
use crate::util::plan::PlanSwitch;
use crate::util::rss_mib;

/// NPU stages for EmbeddingGemma 2. The text backbone, the attention and the
/// vision tower are independent; the audio tower always runs on the CPU.
#[derive(Clone, Copy)]
#[cfg_attr(not(all(feature = "npu", target_arch = "aarch64")), allow(dead_code))]
pub struct NpuOpts {
    pub threads: usize,
    /// Pack the text-backbone projections into resident NPU weights.
    pub text: bool,
    /// Run the text-backbone attention on the NPU.
    pub attn: bool,
    /// Pack the vision tower's projections into resident NPU weights.
    pub vision: bool,
    /// Run the vision tower's attention on the NPU.
    pub vision_attn: bool,
    /// Pack the text projections as resident group-wise int8 (W8A8) instead of fp16.
    pub int8: bool,
    /// K-group width for the resident int8 weights (`--int8-group`).
    ///
    /// The library pins the group-wise K-tile to a divisor of this group and
    /// reads every K-tile's `M x N` int32 partial back to the host, so the
    /// readback (and thus the speed) scales with `K / group`. 32 is the most
    /// accurate; wider groups trade accuracy for speed.
    pub i8_group: usize,
    /// Attempt the block-plan seam (`--plan` / `ROCKET_PLAN`).
    pub plan: PlanSwitch,
}

impl NpuOpts {
    pub fn any(&self) -> bool {
        self.text || self.attn || self.vision || self.vision_attn
    }
}

pub fn load_model(
    model_dir: &Path,
    dtype: DType,
    quant_q8: bool,
    npu: Option<NpuOpts>,
    defer_towers: bool,
    device: &Device,
) -> Result<(Emb2Model, Emb2Config)> {
    let mut ckpt = crate::util::checkpoint::open_in_dir(model_dir)?;
    let cfg = Emb2Config::from_value(ckpt.config_json()?)?;
    let npu = npu.filter(NpuOpts::any);
    #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
    if npu.is_some() {
        bail!("an NPU placement requires an aarch64 build with `--features npu`");
    }
    if dtype == DType::F16 {
        bail!(
            "--dtype f16 is not numerically supported for EmbeddingGemma 2 \
             can produce NaN and (RMSNorm/softmax/PLE precision): cosine drops to 0.98 (text) / 0.70 (image) \
             vs the f32 reference; use f32 or the native bf16"
        );
    }
    crate::gemma::layers::set_model_dtype(dtype);
    let t0 = Instant::now();
    let mut model = Emb2Model::new(&cfg.text_config, device);
    // A f32 body keeps the token table at f16: the gathered rows are cast back
    // per forward, so the body's arithmetic is unchanged, and it halves a 512 MiB
    // table (the same policy qwen3's low-RAM path uses). Native bf16 checkpoints
    // already hold it at 16 bits. `ROCKET_TABLE_F16=0` keeps the f32 table for an
    // A/B. The table is converted straight from the stored dtype by the store
    // adapter ([`BodyCastAdapter`]), and a GGUF source is dequantized element-wise
    // to f16 ([`AnyCheckpoint::load_into_with_f16`]), so the f32 table copy (and
    // its `cast` pass) never exists.
    let table_f16 = dtype == DType::F32
        && std::env::var("ROCKET_TABLE_F16")
            .map(|v| v != "0")
            .unwrap_or(true);
    let cast = BodyCastAdapter { dtype, table_f16 };
    // `--npu` text: pack each projection into resident memory *while* the store
    // applies it, so the model never holds the whole f32/bf16 text body (the old
    // load-then-pack order made that body the load-time peak).
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    let applied = if let Some(opts) = npu.filter(|o| o.text) {
        crate::rocket::init(opts.threads)
            .map_err(|e| anyhow::anyhow!("NPU context creation failed: {e}"))?;
        // Same parameter ids, no lazy initializer: the adapter's `[1, 1]` stub then
        // matches the parameter it replaces.
        model
            .text_mut()
            .for_each_projection_mut(|lin| crate::gemma::layers::drop_linear_weight(lin, device));
        crate::gemma::layers::drop_linear_weight(
            model.text_mut().ple_mut().projection_mut(),
            device,
        );
        let packed = Arc::new(Mutex::new(PackedText::default()));
        let adapter = NpuPackAdapter {
            dtype,
            opts,
            device: device.clone(),
            layers: cfg.text_config.num_hidden_layers,
            ple_dim: cfg.text_config.hidden_size_per_layer_input,
            packed: packed.clone(),
        };
        // The adapter first (it stubs the packed projections), then the usual
        // PyTorch-layout and dtype passes for everything that stays host-resident.
        let adapter = adapter.chain(PyTorchToBurnAdapter).chain(cast.clone());
        let applied = load_store(&mut ckpt, &mut model, Box::new(adapter), table_f16)
            .with_context(|| {
                format!(
                    "load {} text backbone from {}",
                    ckpt.format(),
                    model_dir.display()
                )
            })?;
        finish_packed_text(&mut model, packed, t0.elapsed().as_secs_f64(), opts);
        applied
    } else {
        let adapter = PyTorchToBurnAdapter.chain(cast.clone());
        load_store(&mut ckpt, &mut model, Box::new(adapter), table_f16).with_context(|| {
            format!(
                "load {} text backbone from {}",
                ckpt.format(),
                model_dir.display()
            )
        })?
    };
    #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
    let applied = {
        let adapter = PyTorchToBurnAdapter.chain(cast);
        load_store(&mut ckpt, &mut model, Box::new(adapter), table_f16).with_context(|| {
            format!(
                "load {} text backbone from {}",
                ckpt.format(),
                model_dir.display()
            )
        })?
    };
    if table_f16 {
        println!("token table: f16 (f32 body; ROCKET_TABLE_F16=0 keeps f32)");
    }
    println!(
        "loaded {} text tensors as {:?} from {} in {:.2}s (resident {:.0} MiB anon)",
        applied,
        dtype,
        ckpt.format(),
        t0.elapsed().as_secs_f64(),
        rss_mib()
    );
    if defer_towers {
        println!("towers: deferred (each half loads on first use of its modality)");
    }
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    if let Some(opts) = npu {
        // One NPU engine for the whole process: create it before the eager tower
        // pack below (the text pack re-inits idempotently).
        crate::rocket::init(opts.threads)
            .map_err(|e| anyhow::anyhow!("NPU context creation failed: {e}"))?;
        // The fused glue kernels are part of the NPU placement (the text pack and
        // the vision plan seam both rely on them), so enable them before the
        // eager tower load can register a vision plan.
        crate::gemma::layers::set_npu_glue(true);
        // `--quant q8` keeps the CPU-resident weights in the low-RAM format; the
        // NPU-packed text projections are packed from the full-precision model
        // weights instead (quantizing them first would only lose numerics).
        if quant_q8 {
            if opts.int8 {
                eprintln!(
                    "note: --quant q8 is ignored with --npu-dtype int8 \
                     (the int8 resident path quantizes the model weights directly)"
                );
            } else if opts.text {
                // Packed from the full-precision weights; q8 still governs the
                // CPU-resident towers.
                crate::gemma::layers::set_quantized(true);
                eprintln!(
                    "note: --quant q8 applies to CPU-resident weights only; the text \
                     projections are packed from {dtype:?}"
                );
            } else {
                // The text projections stay on the CPU: quantize them as usual.
                model = quantize_low_ram(model)?;
            }
        }
        if !defer_towers && towers_available(model_dir) {
            // Towers pack into resident fp16 from the model weights and drop
            // their CPU copies (the audio tower stays on the CPU).
            load_towers(
                &mut model,
                model_dir,
                dtype,
                quant_q8 && !opts.int8,
                opts.vision,
                Some(opts.plan),
                crate::gemma::TowerSet::ALL,
                device,
            )?;
        }
        if opts.text {
            return load_npu_text(model, cfg, opts, dtype, device);
        }
        if opts.attn {
            model.text_mut().set_npu_attn(true);
            println!("NPU: text attention offload enabled");
        }
        return Ok((model, cfg));
    }
    let _ = npu;
    if quant_q8 {
        model = quantize_low_ram(model)?;
    }
    if !defer_towers && towers_available(model_dir) {
        load_towers(
            &mut model,
            model_dir,
            dtype,
            quant_q8,
            false,
            None,
            crate::gemma::TowerSet::ALL,
            device,
        )?;
    }
    Ok((model, cfg))
}

/// Whether a towers checkpoint is present: a safetensors `model.safetensors` or a
/// GGUF `mmproj-*.gguf`.
fn towers_available(model_dir: &Path) -> bool {
    model_dir.join("model.safetensors").exists() || find_mmproj(model_dir).is_some()
}

/// Load the requested tower halves into `model` (a no-op for halves already
/// present).
///
/// Text-only loads never call this; `--defer-towers` serving calls it on the
/// first media request with only the halves that request needs — an image or
/// video loads the vision tower and `embed_vision`, audio loads the audio tower
/// and `embed_audio`, a mixed batch both. The other half stays unallocated and
/// loads on its own first use. A `--quant q8` model's halves are mapped to
/// Q8-resident weights here, matching the eager configuration
/// (`#[module(skip)]` keeps them out of the text model's quantization pass) —
/// except the NPU-packed vision tower under `--npu`, which stays f32 so the
/// pack starts from full-precision weights (see [`tower_quant_group`]).
///
/// `npu_pack` (the `--npu` decision, NPU build only) packs the vision half's
/// projections (pack-and-drop) into resident fp16 NPU weights after the store
/// pass and the optional Q8 mapping; `ROCKET_NPU_TOWERS=0` disables it for A/Bs.
#[telemetry::instrument(
    name = "towers.load",
    skip_all,
    fields(vision = need.vision, audio = need.audio)
)]
#[allow(clippy::too_many_arguments)]
pub fn load_towers(
    model: &mut Emb2Model,
    model_dir: &Path,
    dtype: DType,
    quant_q8: bool,
    npu_pack: bool,
    plan: Option<PlanSwitch>,
    need: crate::gemma::TowerSet,
    device: &Device,
) -> Result<()> {
    let need = need.without(model.towers_loaded());
    if need.is_empty() {
        return Ok(());
    }
    if let Some(mmproj) = find_mmproj(model_dir) {
        return load_towers_mmproj(
            model, model_dir, &mmproj, dtype, quant_q8, npu_pack, plan, need, device,
        );
    }
    let path = model_dir.join("model.safetensors");
    if !path.exists() {
        bail!(
            "no vision/audio towers checkpoint in {} (GGUF multimodal towers are not wired yet)",
            model_dir.display()
        );
    }
    let mut ckpt = crate::util::checkpoint::open(&path)?;
    let cfg = Emb2Config::from_value(ckpt.config_json()?)?;
    let npu_towers = npu_towers_enabled(npu_pack);
    if need.vision {
        let vision_cfg = cfg
            .vision_config
            .as_ref()
            .context("checkpoint has no vision_config")?;
        let t0 = Instant::now();
        let part = VisionTowers::new(vision_cfg, cfg.text_config.hidden_size, device);
        let (mut part, applied) =
            load_half(&mut ckpt, part, "vision", dtype, quant_q8, npu_towers)?;
        let (packed, seam) = pack_vision_npu(&mut part, device, npu_pack, plan);
        println!(
            "towers: loaded vision ({:?}{}, {applied} tensors) in {:.2}s (resident {:.0} MiB anon){}",
            dtype,
            vision_policy_suffix(quant_q8, npu_towers),
            t0.elapsed().as_secs_f64(),
            rss_mib(),
            packed
        );
        if let Some(line) = seam {
            println!("{line}");
        }
        model.set_vision_towers(part);
    }
    if need.audio {
        let audio_cfg = cfg
            .audio_config
            .as_ref()
            .context("checkpoint has no audio_config")?;
        let audio_bounds = read_audio_clip_bounds(&mut ckpt, audio_cfg)?;
        let t0 = Instant::now();
        let part = AudioTowers::new(
            audio_cfg,
            &audio_bounds,
            cfg.text_config.hidden_size,
            device,
        );
        let (part, applied) = load_half(&mut ckpt, part, "audio", dtype, quant_q8, npu_towers)?;
        println!(
            "towers: loaded audio ({:?}{}, {applied} tensors) in {:.2}s (resident {:.0} MiB anon)",
            dtype,
            audio_policy_suffix(quant_q8),
            t0.elapsed().as_secs_f64(),
            rss_mib()
        );
        model.set_audio_towers(part);
    }
    Ok(())
}

/// One tower half's store pass plus the optional `--quant q8` mapping. Returns
/// the mapped module and the number of applied tensors.
///
/// The pass sees the whole checkpoint; only the half's own parameters are in the
/// tree, so a missing one is an error (`check_missing`) and the other half's
/// tensors report as unused. The NPU-packed vision half stays f32 because
/// [`tower_quant_group`] excludes it.
/// Store cast for the text body: every float to the model dtype, except the
/// token table, which stays f16 when the body is f32 (see
/// [`TextModel::embed_table_to_f16`]). Converting from the stored dtype in one
/// pass is what keeps the 536 MB f32 table from ever existing.
#[derive(Clone)]
struct BodyCastAdapter {
    dtype: DType,
    table_f16: bool,
}

impl ModuleAdapter for BodyCastAdapter {
    fn adapt(&self, tensor: PackTensor, _ctx: ModuleContext<'_>) -> PackTensor {
        let want = if self.table_f16 && tensor.name.ends_with("embed_tokens.weight") {
            DType::F16
        } else {
            self.dtype
        };
        if !tensor.dtype.is_float() || tensor.dtype == want {
            return tensor;
        }
        let (name, shape) = (tensor.name.clone(), tensor.shape.clone());
        bridge::map_data(tensor, name, want, shape, move |data| {
            data.convert_dtype(want)
        })
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// The text store pass. With `table_f16` the token table is dequantized to f16
/// by the checkpoint (GGUF) and cast in one pass (safetensors), so no f32 table
/// copy is ever built.
fn load_store<M: burn_store::ModuleSnapshot>(
    ckpt: &mut AnyCheckpoint,
    model: &mut M,
    adapter: Box<dyn ModuleAdapter>,
    table_f16: bool,
) -> Result<usize> {
    let is_table = |key: &str| key.ends_with("embed_tokens.weight");
    let result = if table_f16 {
        ckpt.load_into_with_f16(model, adapter, &is_table)
    } else {
        ckpt.load_into_with(model, adapter)
    }?;
    crate::util::store::check_load_report(&result, |_| false)?;
    Ok(result.applied.len())
}

#[telemetry::instrument(
    name = "towers.half",
    skip_all,
    fields(half = name, tensors = tracing::field::Empty)
)]
fn load_half<C, M>(
    ckpt: &mut C,
    part: M,
    name: &str,
    dtype: DType,
    quant_q8: bool,
    npu_towers: bool,
) -> Result<(M, usize)>
where
    C: crate::util::checkpoint::Checkpoint,
    M: burn_store::ModuleSnapshot,
{
    let mut part = part;
    let result = ckpt
        .load_into(&mut part, dtype)
        .with_context(|| format!("load {name} tower"))?;
    crate::util::store::check_missing(&result, |_| false)?;
    let applied = result.applied.len();
    let part = if quant_q8 {
        use crate::util::quant::LowRam;
        let mut mapper = LowRam::new(vec![tower_quant_group(npu_towers)?], Vec::new(), None);
        let part = part.map(&mut mapper);
        crate::util::trim_heap();
        part
    } else {
        part
    };
    tracing::Span::current().record("tensors", applied);
    Ok((part, applied))
}

/// Find a `mmproj-*.gguf` (or plain `mmproj.gguf`) in `model_dir`.
fn find_mmproj(model_dir: &Path) -> Option<std::path::PathBuf> {
    let mut cands: Vec<_> = std::fs::read_dir(model_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && p.file_name()
                    .map(|n| n.to_string_lossy().starts_with("mmproj"))
                    .unwrap_or(false)
        })
        .collect();
    cands.sort();
    cands.into_iter().next()
}

/// Load the requested tower halves from a `clip` `mmproj-*.gguf` (GGUF
/// checkpoints).
#[allow(clippy::too_many_arguments)]
fn load_towers_mmproj(
    model: &mut Emb2Model,
    model_dir: &Path,
    mmproj_path: &Path,
    dtype: DType,
    quant_q8: bool,
    npu_pack: bool,
    plan: Option<PlanSwitch>,
    need: crate::gemma::TowerSet,
    device: &Device,
) -> Result<()> {
    let cfg =
        Emb2Config::from_value(crate::util::checkpoint::open_in_dir(model_dir)?.config_json()?)?;
    let mut ckpt = crate::util::checkpoint::GgufCheckpoint::open_mmproj(mmproj_path)?;
    let npu_towers = npu_towers_enabled(npu_pack);
    if need.vision {
        let vision_cfg = cfg
            .vision_config
            .as_ref()
            .context("config has no vision_config")?;
        let t0 = Instant::now();
        let part = VisionTowers::new(vision_cfg, cfg.text_config.hidden_size, device);
        let (mut part, applied) =
            load_half(&mut ckpt, part, "vision", dtype, quant_q8, npu_towers)?;
        let (packed, seam) = pack_vision_npu(&mut part, device, npu_pack, plan);
        println!(
            "towers: loaded vision from mmproj ({:?}{}, {applied} tensors) in {:.2}s \
             (resident {:.0} MiB anon){}",
            dtype,
            vision_policy_suffix(quant_q8, npu_towers),
            t0.elapsed().as_secs_f64(),
            rss_mib(),
            packed
        );
        if let Some(line) = seam {
            println!("{line}");
        }
        model.set_vision_towers(part);
    }
    if need.audio {
        let audio_cfg = cfg
            .audio_config
            .as_ref()
            .context("config has no audio_config")?;
        let audio_bounds = read_audio_clip_bounds_mmproj(&mut ckpt, audio_cfg)?;
        let t0 = Instant::now();
        let part = AudioTowers::new(
            audio_cfg,
            &audio_bounds,
            cfg.text_config.hidden_size,
            device,
        );
        let (part, applied) = load_half(&mut ckpt, part, "audio", dtype, quant_q8, npu_towers)?;
        println!(
            "towers: loaded audio from mmproj ({:?}{}, {applied} tensors) in {:.2}s \
             (resident {:.0} MiB anon)",
            dtype,
            audio_policy_suffix(quant_q8),
            t0.elapsed().as_secs_f64(),
            rss_mib()
        );
        model.set_audio_towers(part);
    }
    Ok(())
}

/// Whether the towers will actually be NPU-packed: `--npu` on an NPU build with
/// the `ROCKET_NPU_TOWERS=0` A/B switch not set. The pack decision drives the
/// vision half's load policy below (a packed tower is loaded in f32, not Q8).
fn npu_towers_enabled(npu_pack: bool) -> bool {
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    {
        npu_pack && !std::env::var("ROCKET_NPU_TOWERS").is_ok_and(|v| v == "0")
    }
    #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
    {
        let _ = npu_pack;
        false
    }
}

/// The vision half's `towers: loaded` policy suffix.
fn vision_policy_suffix(quant_q8: bool, npu_towers: bool) -> &'static str {
    match (quant_q8, npu_towers) {
        // The packed vision half is loaded in f32 by construction.
        (_, true) => ", f32 for the NPU pack",
        (true, false) => ", q8-resident",
        (false, false) => "",
    }
}

/// The audio half's `towers: loaded` policy suffix.
fn audio_policy_suffix(quant_q8: bool) -> &'static str {
    if quant_q8 { ", q8-resident" } else { "" }
}

/// Pack the loaded vision half's projections into resident NPU memory when
/// `--npu` is on.
///
/// Returns the `towers: loaded` line suffix (empty when the pack is off, or on
/// builds without NPU support) and, when the `--plan` seam is on for the vision
/// stage, the `vision: plan seam …` line to print after the loaded line.
/// `ROCKET_NPU_TOWERS=0` is the A/B off-switch (default on under `--npu`): with
/// it the tower keeps its Q8/f32 CPU weights and `lin` runs on flex, so there is
/// nothing for a plan to name.
fn pack_vision_npu(
    towers: &mut VisionTowers,
    device: &Device,
    npu_pack: bool,
    plan: Option<crate::util::plan::PlanSwitch>,
) -> (String, Option<String>) {
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    {
        let plan = plan.filter(|p| p.on);
        if npu_pack && npu_towers_enabled(npu_pack) {
            let t0 = Instant::now();
            let (weights, bytes) = towers.pack_npu(device);
            crate::util::trim_heap();
            let seam = plan.map(|plan| {
                // The plan executor's RMSNorm is the fused kernel the glue
                // wrapper installs; with `ROCKET_GLUE=0` the per-op tower
                // would use flex's, so a plan run would not be bit-identical.
                if crate::gemma::layers::model_dtype() == DType::F32
                    && crate::gemma::layers::npu_glue()
                {
                    let (planned, total) = towers.register_plans();
                    format!(
                        "vision: plan seam on {planned}/{total} layers ({})",
                        plan.reason()
                    )
                } else {
                    format!(
                        "vision: plan seam skipped ({}, needs --dtype f32 + fused glue)",
                        plan.reason()
                    )
                }
            });
            (
                format!(
                    ", +{weights} weights packed ({:.2} GiB NPU in {:.2}s)",
                    bytes as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64()
                ),
                seam,
            )
        } else if let (true, Some(plan)) = (npu_pack, plan) {
            // `ROCKET_NPU_TOWERS=0`: the tower stays on the CPU, so a plan has
            // no resident weights to name.
            (
                String::new(),
                Some(format!(
                    "vision: plan seam skipped ({}, ROCKET_NPU_TOWERS=0 keeps the tower on the CPU)",
                    plan.reason()
                )),
            )
        } else {
            (String::new(), None)
        }
    }
    #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
    {
        let _ = (towers, device, npu_pack, plan);
        (String::new(), None)
    }
}

/// Audio `Gemma4ClippableLinear` bounds from the mmproj clip scalars.
fn read_audio_clip_bounds_mmproj(
    ckpt: &mut crate::util::checkpoint::GgufCheckpoint,
    cfg: &crate::gemma::config::AudioConfig,
) -> Result<std::collections::HashMap<String, crate::gemma::layers::ClipBounds>> {
    // (mmproj module prefix, tower module name).
    const PAIRS: [(&str, &str); 10] = [
        ("attn_q", "self_attn.q_proj"),
        ("attn_k", "self_attn.k_proj"),
        ("attn_v", "self_attn.v_proj"),
        ("attn_out", "self_attn.post"),
        ("ffn_up", "feed_forward1.ffw_layer_1"),
        ("ffn_down", "feed_forward1.ffw_layer_2"),
        ("ffn_up_1", "feed_forward2.ffw_layer_1"),
        ("ffn_down_1", "feed_forward2.ffw_layer_2"),
        ("conv_pw1", "lconv1d.linear_start"),
        ("conv_pw2", "lconv1d.linear_end"),
    ];
    let mut bounds = std::collections::HashMap::new();
    for layer in 0..cfg.num_hidden_layers {
        for (clip, name) in PAIRS {
            let base = format!("a.blk.{layer}.{clip}");
            let mut read = |suffix: &str| -> Result<f32> {
                let data = ckpt
                    .get_raw(&format!("{base}.{suffix}"), DType::F32)?
                    .ok_or_else(|| anyhow::anyhow!("missing clip scalar {base}.{suffix}"))?;
                let v: Vec<f32> = data.try_to_vec()?;
                v.first()
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("empty clip scalar {base}.{suffix}"))
            };
            let clipb = crate::gemma::layers::ClipBounds {
                input_min: read("input_min")?,
                input_max: read("input_max")?,
                output_min: read("output_min")?,
                output_max: read("output_max")?,
            };
            bounds.insert(format!("layers.{layer}.{name}"), clipb);
        }
    }
    Ok(bounds)
}

/// Pack the text backbone's projections into resident NPU buffers (HF `[N, K]`
/// layout, one pack per weight) and drop the f32 copies. `opts.int8` packs
/// group-wise int8 resident weights (W8A8, group `opts.i8_group`) instead of fp16.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn load_npu_text(
    mut model: Emb2Model,
    cfg: Emb2Config,
    opts: NpuOpts,
    dtype: DType,
    device: &Device,
) -> Result<(Emb2Model, Emb2Config)> {
    // The text projections were packed into resident memory while the store
    // applied them (see `NpuPackAdapter`); this only finishes the placement.
    let _ = device;
    if opts.attn {
        model.text_mut().set_npu_attn(true);
    }
    crate::gemma::layers::set_npu_glue(true);

    // Plan seam (P2): one extension call per text block. The executor replays the
    // block's per-op sequence with the same kernels, so a plan run is
    // bit-identical; only the f32 body with NPU attention and the fused glue
    // registers (a bf16 body or CPU attention keeps the per-op path, and a
    // missing packed weight skips just that layer). The int8 text pack is
    // excluded: its weights live in the int8 registry, not the resident fp16 one
    // the plan's ids name. `--plan` (default auto) decides whether to attempt it;
    // `ROCKET_PLAN` is the A/B override, resolved once in `util::plan`.
    if opts.plan.on {
        if dtype == DType::F32 && opts.attn && !opts.int8 && crate::util::glue::glue() {
            let (planned, total) = model.text_mut().register_plans();
            println!(
                "text: plan seam on {planned}/{total} layers ({})",
                opts.plan.reason()
            );
        } else {
            println!(
                "text: plan seam skipped ({}, needs --dtype f32 + NPU attention + fp16 text + fused glue)",
                opts.plan.reason()
            );
        }
    }

    crate::util::trim_heap();
    Ok((model, cfg))
}

/// Text projections packed during the store pass.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
#[derive(Default)]
struct PackedText {
    /// `module path` (no `.weight`) -> resident weight.
    weights: std::collections::HashMap<String, crate::rocket::WeightId>,
    /// The PLE table's per-layer weights, in layer order.
    ple: Vec<crate::rocket::WeightId>,
    bytes: usize,
}

/// Packs the text projections as the store applies them (`--npu`).
///
/// The old order loaded the whole f32/bf16 text body (1.08 GiB at f32) into the
/// model, then packed each weight and dropped the CPU copy, so the load peak was
/// the full body. Packing in `adapt` keeps one tensor resident at a time;
/// `bridge::map_data` replaces each with the `[1, 1]` stub the parameters were
/// pre-sized to. Weight data arrives in the checkpoint's HF `[N, K]` layout,
/// which is exactly the NPU's, so no transpose is needed either.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
struct NpuPackAdapter {
    dtype: DType,
    opts: NpuOpts,
    device: Device,
    layers: usize,
    ple_dim: usize,
    packed: std::sync::Arc<std::sync::Mutex<PackedText>>,
}

#[cfg(all(feature = "npu", target_arch = "aarch64"))]
impl NpuPackAdapter {
    fn packed(path: &str) -> Option<bool> {
        packed_text_projection(path)
    }
}

/// Which text parameters the `--npu` pack replaces: `Some(true)` for the PLE
/// table (split into one weight per layer), `Some(false)` for a single
/// projection, `None` for everything that stays host-resident. Only the text
/// backbone matches; the towers have their own store pass and keep the
/// load-then-pack path.
#[cfg_attr(
    not(all(feature = "npu", target_arch = "aarch64")),
    allow(dead_code) // the NPU pack is the only caller; the test still checks it
)]
fn packed_text_projection(path: &str) -> Option<bool> {
    if !path.starts_with("language_model.") {
        return None;
    }
    let path = path.strip_suffix(".weight").unwrap_or(path);
    if path.ends_with("ple.per_layer_model_projection") {
        return Some(true);
    }
    const SUFFIXES: [&str; 10] = [
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.o_proj",
        ".mlp.gate_proj",
        ".mlp.up_proj",
        ".mlp.down_proj",
        ".ple_block.per_layer_input_gate",
        ".ple_block.per_layer_projection",
        ".embedding_projection",
    ];
    SUFFIXES.iter().any(|s| path.ends_with(s)).then_some(false)
}

#[cfg(test)]
mod tests {
    use super::packed_text_projection;

    #[test]
    fn the_npu_pack_matches_only_the_text_projections() {
        // Module paths (the visitor form) and parameter paths (the adapter form).
        for (path, want) in [
            ("language_model.layers.0.self_attn.q_proj", Some(false)),
            ("language_model.layers.23.mlp.down_proj.weight", Some(false)),
            ("language_model.embedding_projection", Some(false)),
            (
                "language_model.layers.5.ple_block.per_layer_projection",
                Some(false),
            ),
            ("language_model.ple.per_layer_model_projection", Some(true)),
            ("language_model.embed_tokens.weight", None),
            ("language_model.norm.weight", None),
            ("vision_tower.layers.0.mlp.gate_proj.weight", None),
            (
                "audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight",
                None,
            ),
        ] {
            assert_eq!(packed_text_projection(path), want, "{path}");
        }
    }
}

#[cfg(all(feature = "npu", target_arch = "aarch64"))]
impl ModuleAdapter for NpuPackAdapter {
    fn adapt(&self, tensor: PackTensor, _ctx: ModuleContext<'_>) -> PackTensor {
        let name = tensor.name.clone();
        let Some(is_ple) = Self::packed(&name) else {
            return tensor;
        };
        let path = name.strip_suffix(".weight").unwrap_or(&name).to_string();
        let packed = self.packed.clone();
        let (opts, device, dtype) = (self.opts, self.device.clone(), self.dtype);
        let (layers, ple_dim) = (self.layers, self.ple_dim);
        bridge::map_data(tensor, name, dtype, Shape::new([1, 1]), move |data| {
            let data = data.convert_dtype(dtype);
            let [n, k] = data.shape().dims::<2>();
            let bytes = if opts.int8 { 1 } else { 2 };
            let t: Tensor<2> = Tensor::from_data(data, (&device, dtype));
            let mut g = packed.lock().unwrap_or_else(|p| p.into_inner());
            if is_ple {
                assert_eq!(n, layers * ple_dim, "PLE projection rows");
                for i in 0..layers {
                    let part = t.clone().slice([i * ple_dim..(i + 1) * ple_dim, 0..k]);
                    g.ple.push(pack_resident_weight(part, &opts));
                }
                g.bytes += n * k * bytes;
            } else {
                g.weights
                    .insert(path.clone(), pack_resident_weight(t, &opts));
                g.bytes += n * k * bytes;
            }
            TensorData::new(vec![0.0f32], [1, 1])
        })
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(Self {
            dtype: self.dtype,
            opts: self.opts,
            device: self.device.clone(),
            layers: self.layers,
            ple_dim: self.ple_dim,
            packed: self.packed.clone(),
        })
    }
}

/// One `[N, K]` weight (already in the NPU's layout) into resident memory.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn pack_resident_weight(w: Tensor<2>, opts: &NpuOpts) -> crate::rocket::WeightId {
    if opts.int8 {
        crate::rocket::pack_i8(w, opts.i8_group)
    } else {
        crate::rocket::pack(w)
    }
}

/// Bind the packed weights to their parameters and install the PLE chunks.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn finish_packed_text(
    model: &mut Emb2Model,
    packed: std::sync::Arc<std::sync::Mutex<PackedText>>,
    seconds: f64,
    opts: NpuOpts,
) {
    use burn::module::{ModuleVisitor, Param};

    #[derive(Default)]
    struct Paths {
        stack: Vec<String>,
        out: Vec<(String, burn::module::ParamId)>,
    }
    impl ModuleVisitor for Paths {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.stack.push(name.to_string());
        }
        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.stack.pop();
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.out.push((self.stack.join("."), param.id));
        }
    }
    let mut packed = match std::sync::Arc::try_unwrap(packed) {
        Ok(m) => m.into_inner().unwrap_or_else(|p| p.into_inner()),
        Err(arc) => std::mem::take(&mut *arc.lock().unwrap_or_else(|p| p.into_inner())),
    };
    let ple = std::mem::take(&mut packed.ple);
    model.text_mut().ple_mut().set_chunks(ple);
    let mut paths = Paths::default();
    model.visit(&mut paths);
    let mut count = 0usize;
    for (path, id) in paths.out {
        // The visitor path is the module path (`...q_proj`); the stash key is the
        // adapter's parameter path with `.weight` already stripped. Accept either
        // form so the binding cannot depend on which one Burn reports.
        let key = path.strip_suffix(".weight").unwrap_or(&path);
        if let Some(wid) = packed.weights.remove(key) {
            crate::gemma::layers::register_npu_weight_id(id, wid);
            count += 1;
        }
    }
    if !packed.weights.is_empty() {
        eprintln!(
            "warning: {} packed text weights matched no parameter (e.g. {:?})",
            packed.weights.len(),
            packed.weights.keys().next()
        );
    }
    let ple_count = model.text().ple_chunks_len();
    println!(
        "NPU: offloaded {} text projections ({:.2} GiB, {} threads) in {:.2}s \
         ({}, attention on the {}; resident {:.0} MiB anon)",
        count + ple_count,
        packed.bytes as f64 / (1u64 << 30) as f64,
        opts.threads,
        seconds,
        if opts.int8 {
            "int8 g32".to_string()
        } else {
            "resident fp16".to_string()
        },
        if opts.attn { "NPU" } else { "CPU" },
        rss_mib()
    );
}

/// Low-RAM mode (`--quant q8`): projection weights stay Q8_0-quantized
/// (symmetric int8, 32-value blocks, f16 block scales = llama.cpp's Q8_0) and
/// are dequantized per call, so only the current layer's f32 weights are
/// materialized. The embedding table, norms, scalars and position tables stay
/// f32.
///
/// The text backbone only: the towers are a `#[module(skip)]` field, so their
/// pass quantizes them itself ([`load_towers`]).
fn quantize_low_ram(model: Emb2Model) -> Result<Emb2Model> {
    use crate::util::quant::LowRam;

    let t0 = Instant::now();
    let mut mapper = LowRam::new(vec![projection_group()?], Vec::new(), None);
    let model = model.map(&mut mapper);
    crate::gemma::layers::set_quantized(true);
    crate::util::trim_heap();
    println!(
        "Q8-resident text projections in {:.2}s (resident {:.0} MiB anon)",
        t0.elapsed().as_secs_f64(),
        rss_mib()
    );
    Ok(model)
}

/// The projection module paths `--quant q8` keeps Q8-resident (text backbone and
/// both towers — the quantize passes and the deferred towers load share it).
fn projection_group() -> Result<burn::module::ParamGroup> {
    crate::util::quant::param_group(
        r"(q_proj|k_proj|v_proj|o_proj|post|relative_k_proj|gate_proj|up_proj|down_proj|per_layer_model_projection|per_layer_input_gate|per_layer_projection|embedding_projection|input_proj|input_proj_linear|ffw_layer_1|ffw_layer_2|linear_start|linear_end|output_proj)\.(linear\.)?weight$",
    )
}

/// The Q8 group a towers pass applies: under `--npu` the NPU-packed vision tower
/// and `embed_vision` are excluded, so the pack starts from f32 weights (the
/// audio tower, which stays on the CPU, keeps the q8 mapping). Without the pack,
/// the whole tower tree is mapped as before.
fn tower_quant_group(npu_towers: bool) -> Result<burn::module::ParamGroup> {
    let group = projection_group()?;
    if !npu_towers {
        return Ok(group);
    }
    let packed = crate::util::quant::param_group(r"^(vision_tower|embed_vision)\.")?;
    Ok(group.exclude(packed))
}

/// Read the audio tower's `Gemma4ClippableLinear` clip bounds (`input_min` etc.
/// scalars) straight from the checkpoint, keyed by module path relative to
/// `audio_tower` (e.g. `layers.0.feed_forward1.ffw_layer_1`).
fn read_audio_clip_bounds(
    ckpt: &mut AnyCheckpoint,
    cfg: &crate::gemma::config::AudioConfig,
) -> Result<std::collections::HashMap<String, crate::gemma::layers::ClipBounds>> {
    let mut read = |key: &str| -> Result<f32> {
        let data = ckpt
            .get(key, DType::F32)?
            .ok_or_else(|| anyhow::anyhow!("missing clip scalar {key}"))?;
        let v: Vec<f32> = data.try_to_vec()?;
        v.first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("empty clip scalar {key}"))
    };
    let names = [
        "feed_forward1.ffw_layer_1",
        "feed_forward1.ffw_layer_2",
        "feed_forward2.ffw_layer_1",
        "feed_forward2.ffw_layer_2",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.post",
        "lconv1d.linear_start",
        "lconv1d.linear_end",
    ];
    let mut bounds = std::collections::HashMap::new();
    for layer in 0..cfg.num_hidden_layers {
        for name in names {
            let base = format!("audio_tower.layers.{layer}.{name}");
            let clip = crate::gemma::layers::ClipBounds {
                input_min: read(&format!("{base}.input_min"))?,
                input_max: read(&format!("{base}.input_max"))?,
                output_min: read(&format!("{base}.output_min"))?,
                output_max: read(&format!("{base}.output_max"))?,
            };
            bounds.insert(format!("layers.{layer}.{name}"), clip);
        }
    }
    Ok(bounds)
}
