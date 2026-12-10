//! Loading for the Gemma 4 generation checkpoint (E2B-it).
//!
//! The 10.25 GB checkpoint holds 5.12B parameters, half of them in two huge
//! token tables. Loading it as f32 and casting afterwards would need ~30 GB of
//! RAM, so a store adapter converts each tensor to its final dtype *while it is
//! applied*:
//!
//! - the two `embed_tokens*` tables become f16 (exact: the source is bf16, and
//!   f16 has more mantissa bits), which halves the dominant 9.4 GB table;
//! - the projection weights (`Struct:Linear`) stay f32 by default (parity), or
//!   become Q8_0 when `--quant q8` is set;
//! - everything else (norms, scalars) stays f32.
//!
//! The LM head is tied to `embed_tokens` (the checkpoint has no `lm_head`
//! tensor); the loader materializes the transposed table once for logits.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use burn::prelude::*;
use burn::tensor::DType;
use burn_store::burn_pack::Tensor as PackTensor;
use burn_store::{
    ModuleAdapter, ModuleContext, ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore, bridge,
};

use crate::gemma::config::Emb2Config;
use crate::gemma::gemma4::model::{AudioTowers, GenRoot, GenTextModel, VisionTowers};
use crate::gemma::layers::ClipBounds;
use crate::server::telemetry;
use crate::util::checkpoint::{AnyCheckpoint, Checkpoint};

/// Pack the generation model's text projections into resident fp16 NPU weights
/// for the prefill pass. `keep_cpu` retains the f32 copies (decode runs on the
/// CPU); with `keep_cpu == false` the CPU copies are dropped, and decode must
/// also run on the NPU (set `ROCKET_NPU_DECODE=1` to test that path).
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
pub fn pack_text_for_prefill(
    model: &mut GenRoot,
    threads: usize,
    device: &Device,
    keep_cpu: bool,
    npu_decode: bool,
) -> Result<()> {
    use crate::gemma::layers;
    crate::rocket::init(threads)
        .map_err(|e| anyhow::anyhow!("NPU context creation failed: {e}"))?;
    layers::set_npu_prefill_only(keep_cpu && !npu_decode);
    let t0 = std::time::Instant::now();
    let mut count = 0usize;
    let mut bytes = 0usize;
    model.text_mut().for_each_projection_mut(|lin| {
        let (n, k) = layers::pack_linear_into_npu(lin, device, keep_cpu);
        count += 1;
        bytes += n * k * 2;
    });
    if !keep_cpu {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            libc::malloc_trim(0);
        }
    }
    println!(
        "NPU: packed {count} text projections ({:.2} GiB f16) in {:.2}s; \
         prefill on the NPU, decode on the CPU{} (resident {:.0} MiB anon)",
        bytes as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64(),
        if keep_cpu { " (CPU copies kept)" } else { "" },
        crate::util::rss_mib()
    );
    Ok(())
}

/// Worker-thread count for the QAT per-channel int8 NPU path (`--npu-dtype int8`
/// on a Gemma 4 QAT checkpoint); 0 = off. Set before [`load_gen_model`]: the
/// checkpoint adapter then packs each text linear straight into resident NPU
/// memory while the store applies it, so no float copy is ever materialized.
static QAT_NPU_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The plan seam is mandatory for the QAT NPU path: the per-op QAT path is not
/// shipped (the plan carries the causal block, KV sharing and the new-KV output).
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
static QAT_NPU_PLAN: AtomicBool = AtomicBool::new(false);

/// Keep a QAT checkpoint's linears packed and serve them from the memory-mapped
/// file (`--device cpu` on a QAT Gemma 4 checkpoint). Set before the load.
static QAT_CPU_MODE: AtomicBool = AtomicBool::new(false);

pub fn set_qat_cpu() {
    if std::env::var("ROCKET_QAT_CPU").is_ok_and(|v| v == "0") {
        return;
    }
    crate::gemma::layers::clear_qat_cpu_weights();
    QAT_CPU_MODE.store(true, Ordering::Relaxed);
}

pub fn qat_cpu_mode() -> bool {
    QAT_CPU_MODE.load(Ordering::Relaxed)
}

#[cfg(all(feature = "npu", target_arch = "aarch64"))]
pub fn set_qat_npu(threads: usize, plan: bool) {
    QAT_NPU_THREADS.store(threads, std::sync::atomic::Ordering::Relaxed);
    QAT_NPU_PLAN.store(plan, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn qat_npu_plan() -> bool {
    QAT_NPU_PLAN.load(std::sync::atomic::Ordering::Relaxed)
}

fn qat_npu_threads() -> Option<usize> {
    match QAT_NPU_THREADS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// Pack 2/4-bit QAT linears as resident int4 by default (the decode memory
/// path); `ROCKET_QAT_INT4=0` keeps the int8 reference.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn qat_npu_int4() -> bool {
    std::env::var("ROCKET_QAT_INT4")
        .map(|v| v != "0")
        .unwrap_or(true)
}

/// Full paths the packed-mmap store pass must skip (they are served from the
/// mapping, and their lazy parameters are never materialized).
static QAT_SKIP: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
    std::sync::Mutex::new(None);

fn set_qat_skip(paths: impl IntoIterator<Item = String>) {
    *QAT_SKIP
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(paths.into_iter().collect());
}

fn clear_qat_skip() {
    *QAT_SKIP
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

/// The `PathFilter` predicate: include every parameter except the packed/served
/// ones. (The store filters after adapting, so the adapter in packed mode must
/// also be the plain dtype one — no QAT unpack.)
fn qat_filter_include(path: &str, _container: &str) -> bool {
    let guard = QAT_SKIP
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    !guard.as_ref().is_some_and(|s| s.contains(path))
}

fn packed_filter() -> burn_store::PathFilter {
    burn_store::PathFilter::new().with_predicate(qat_filter_include)
}

/// Packed linears of one store pass, by full tensor name (`...q_proj.weight`).
fn build_packed(
    file: &crate::gemma::qat::PackedFile,
    qat: &crate::gemma::qat::QatConfig,
    scales: &QatScales,
    prefix: &str,
) -> Result<std::collections::HashMap<String, Arc<crate::gemma::qat_cpu::PackedLinear>>> {
    use crate::gemma::qat::values_per_byte;
    let mut out = std::collections::HashMap::new();
    for name in file.names() {
        if !name.starts_with(prefix) || !name.ends_with(".weight") {
            continue;
        }
        let module = &name[..name.len() - ".weight".len()];
        if module.ends_with(".lm_head") {
            // Tied to `embed_tokens`; the model has no such parameter.
            continue;
        }
        let Some(scale) = scales.get(module) else {
            continue;
        };
        let Some(bits) = qat.bits_for(module) else {
            // A scale without a conversion rule would otherwise load the U8
            // codes as float bytes through the plain adapter.
            anyhow::bail!("{name}: has QAT scales but is marked not-converted");
        };
        let shape = file.shape(name)?;
        if shape.len() != 2 {
            continue;
        }
        let (n, packed_k) = (shape[0], shape[1]);
        // A per-channel linear: one scale per output row. Block-scaled weights
        // are the token tables (`embedding_quantized`), not `.weight` linears;
        // anything else here would otherwise load as garbage bytes.
        if scale.weight_scale.len() != n {
            anyhow::bail!(
                "{name}: {} scales for {n} output rows (not a per-channel linear)",
                scale.weight_scale.len()
            );
        }
        let k = packed_k * values_per_byte(bits);
        let data = file
            .byte_view(name)
            .with_context(|| format!("map packed weight {name}"))?;
        let Some(weight) = crate::gemma::qat_cpu::PackedLinear::from_parts(bits, n, k, data, scale)
        else {
            anyhow::bail!(
                "{name}: {bits}-bit packed weight [{n}, {packed_k}] with {} scales is not a \
                 per-channel linear",
                scale.weight_scale.len()
            );
        };
        out.insert(name.clone(), Arc::new(weight));
    }
    Ok(out)
}

/// Bind the packed map to the loaded module's parameter ids and register them.
fn bind_packed<M: burn::module::Module>(
    model: &M,
    packed: &mut std::collections::HashMap<String, Arc<crate::gemma::qat_cpu::PackedLinear>>,
) -> usize {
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
    let mut paths = Paths::default();
    model.visit(&mut paths);
    let mut bound = 0usize;
    for (path, id) in paths.out {
        if let Some(weight) = packed.remove(&path) {
            crate::gemma::layers::register_qat_cpu_weight(id, weight);
            bound += 1;
        }
    }
    bound
}

/// Whether `model_dir` holds a pre-quantized Gemma (QAT) safetensors checkpoint.
pub fn is_qat_checkpoint(model_dir: &Path) -> bool {
    std::fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|c| crate::gemma::qat::QatConfig::from_json(&c).ok().flatten())
        .is_some()
}

/// The nine per-layer projections the QAT NPU path packs (module-path suffixes).
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
const QAT_NPU_PROJECTIONS: [&str; 9] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "per_layer_input_gate",
    "per_layer_projection",
];

#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn is_qat_npu_projection(module_path: &str) -> bool {
    module_path.starts_with("model.language_model.layers.")
        && QAT_NPU_PROJECTIONS
            .iter()
            .any(|p| module_path.ends_with(&format!(".{p}")))
}

/// Per-tensor dtype selection, applied during loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadDtype {
    /// f32 projections and body (parity).
    F32,
    /// f16 projections: half the memory, f16 GEMM; the body stays f32.
    F16,
    /// f16 during load, then Q8_0-resident (memory-only: decode dequantizes).
    Q8,
    /// The checkpoint's native bf16 throughout: projections, tables and body.
    Bf16,
}

impl LoadDtype {
    /// The dtype linear projections (and the tied LM head) load in.
    pub fn tensor_dtype(self) -> DType {
        match self {
            LoadDtype::F32 => DType::F32,
            LoadDtype::F16 | LoadDtype::Q8 => DType::F16,
            LoadDtype::Bf16 => DType::BF16,
        }
    }

    /// Map the checkpoint's native float dtype to a `LoadDtype` (bf16 for the
    /// current safetensors checkpoints; GGUF defaults to f16 projections/tables).
    pub fn from_native(model_dir: &Path) -> Self {
        match crate::util::checkpoint::find_in_dir(model_dir) {
            Ok(p)
                if p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf")) =>
            {
                LoadDtype::F16
            }
            Ok(p) => match crate::util::store::native_dtype(&p) {
                DType::F16 => LoadDtype::F16,
                DType::F32 => LoadDtype::F32,
                _ => LoadDtype::Bf16,
            },
            Err(_) => LoadDtype::Bf16,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadDtypeAdapter {
    /// Linear projections.
    linear: DType,
    /// Token tables (`embed_tokens*`).
    table: DType,
    /// Every other float tensor in the module tree (norms, scalars, ...).
    rest: DType,
}

impl LoadDtypeAdapter {
    pub fn new(_device: &Device, dtype: LoadDtype) -> Self {
        match dtype {
            LoadDtype::F32 => Self {
                linear: DType::F32,
                // f16 tables halve the dominant table while staying exact for
                // bf16 sources; the gathered rows are cast back per forward.
                table: DType::F16,
                rest: DType::F32,
            },
            LoadDtype::F16 | LoadDtype::Q8 => Self {
                linear: DType::F16,
                table: DType::F16,
                rest: DType::F32,
            },
            LoadDtype::Bf16 => Self {
                linear: DType::BF16,
                table: DType::BF16,
                // The generation model computes in f32 (f32 softmax/PLE/logits);
                // norms and scalars must match the body.
                rest: DType::F32,
            },
        }
    }
}

impl LoadDtypeAdapter {
    /// Keep the token tables in f32 (QAT checkpoints dequantize to f32).
    pub fn with_f32_tables(mut self, on: bool) -> Self {
        if on {
            self.table = DType::F32;
        }
        self
    }
}

impl ModuleAdapter for LoadDtypeAdapter {
    fn adapt(&self, tensor: PackTensor, ctx: ModuleContext<'_>) -> PackTensor {
        let name = tensor.name.clone();
        let shape = tensor.shape.clone();
        let is_table = name.ends_with("embed_tokens.weight")
            || name.ends_with("embed_tokens_per_layer.weight");
        let is_linear = ctx.module_type() == Some("Struct:Linear");

        let target = if is_table {
            self.table
        } else if is_linear {
            // f16 during load (halves the f32 footprint); the Q8 pass runs after
            // the model is fully loaded, because the store applies tensors in the
            // backend's packed layout, which cannot be produced from the adapter.
            self.linear
        } else {
            self.rest
        };
        bridge::map_data(tensor, name, target, shape, move |data| {
            data.convert_dtype(target)
        })
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Vision-tower `Gemma4ClippableLinear` paths (E2B ships clip bounds for these;
/// EmbeddingGemma 2 does not).
pub const VISION_LINEAR_NAMES: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

/// Audio-tower `Gemma4ClippableLinear` paths (same as the EmbeddingGemma 2 round).
pub const AUDIO_LINEAR_NAMES: [&str; 10] = [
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

/// Read `input_min/max`, `output_min/max` scalars for every clippable linear of
/// `layers` layers, keyed `layers.{i}.{name}` (relative to the tower root).
pub fn read_clip_bounds(
    model_dir: &std::path::Path,
    key_prefix: &str,
    names: &[&str],
    layers: usize,
) -> Result<std::collections::HashMap<String, ClipBounds>> {
    use burn_store::ModuleStore;
    let mut store = SafetensorsStore::from_file(model_dir.join("model.safetensors"));
    let mut read = |key: &str| -> Result<f32> {
        let tensor = store
            .get_tensor(key)?
            .ok_or_else(|| anyhow::anyhow!("missing clip scalar {key}"))?;
        let data = burn_store::bridge::to_data(tensor)?.convert_dtype(DType::F32);
        let v: Vec<f32> = data.try_to_vec()?;
        v.first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("empty clip scalar {key}"))
    };
    let mut bounds = std::collections::HashMap::new();
    for layer in 0..layers {
        for name in names {
            let base = format!("{key_prefix}.{layer}.{name}");
            bounds.insert(
                format!("layers.{layer}.{name}"),
                ClipBounds {
                    input_min: read(&format!("{base}.input_min"))?,
                    input_max: read(&format!("{base}.input_max"))?,
                    output_min: read(&format!("{base}.output_min"))?,
                    output_max: read(&format!("{base}.output_max"))?,
                },
            );
        }
    }
    Ok(bounds)
}

/// Load the E2B model text backbone (`model.language_model.*`) and, unless
/// `defer_towers`, the Gemma 4 vision/audio towers (`model.vision_tower.*`,
/// `model.audio_tower.*`). Deferred towers are installed by [`load_towers`] on
/// the first media request (they cost ~1.9 GiB in f32).
pub fn load_gen_model(
    model_dir: &std::path::Path,
    dtype: LoadDtype,
    device: &Device,
    defer_towers: bool,
) -> Result<(GenRoot, Emb2Config)> {
    // GGUF checkpoints: text via the checkpoint trait; QAT and the towers are
    // safetensors, except the towers also load from a `mmproj-*.gguf` when present.
    {
        let mut ckpt = crate::util::checkpoint::open_in_dir(model_dir)?;
        if ckpt.format() == "gguf" {
            return load_gen_model_gguf(&mut ckpt, model_dir, dtype, device, defer_towers);
        }
    }
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    anyhow::ensure!(
        qat_npu_threads().is_none() || qat_npu_plan(),
        "the QAT NPU path requires ROCKET_PLAN/--plan (the per-op QAT path is not implemented)"
    );
    let cfg = Emb2Config::from_file(&model_dir.join("config.json"))?;
    let t0 = std::time::Instant::now();
    let mut model = GenRoot::new(&cfg.text_config, device);
    // Pre-quantized (QAT) checkpoints carry a `quantization_config`; their
    // weights are packed INT2/4/8 with scales and SRQ activation rounding.
    let cfg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let qat = crate::gemma::qat::QatConfig::from_json(&cfg_json)?;
    if qat.is_some() {
        // The packed token tables are read separately; stub the parameters
        // first so the dequantized tables are never allocated.
        model.text_mut().shrink_ple_table(device);
        model.text_mut().shrink_embed_table(device);
    }
    if std::env::var_os("ROCKET_PHASE_LOG").is_some() {
        eprintln!(
            "load stage [model built+shrunk]: {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }
    // Fully memory-mapped CPU path: the packed weights stay byte views of the
    // checkpoint and are computed on the fly; the store pass only applies the
    // small float tensors (norms, the unquantized projection) and skips every
    // packed weight *before* it would be read. The NPU pack is the alternative
    // route and owns its own adapter.
    let mmap_mode = qat.is_some() && qat_cpu_mode() && qat_npu_threads().is_none();
    let mapped = if mmap_mode {
        Some(std::sync::Arc::new(crate::gemma::qat::PackedFile::open(
            &model_dir.join("model.safetensors"),
        )?))
    } else {
        None
    };
    let mut store =
        SafetensorsStore::from_file(model_dir.join("model.safetensors")).allow_partial(true);
    let scales = match &qat {
        Some(_) => {
            let scales = match &mapped {
                Some(file) => crate::gemma::qat::read_scales_mapped(file)?,
                None => crate::gemma::qat::read_scales(&mut store)?,
            };
            println!("QAT checkpoint: {} quantized modules", scales.len());
            Some(std::sync::Arc::new(scales))
        }
        None => None,
    };
    let mut packed_text = match (&mapped, &qat, &scales) {
        (Some(file), Some(qat), Some(scales)) => {
            let t = std::time::Instant::now();
            let packed = build_packed(file, qat, scales, "model.language_model.")?;
            let bytes: usize = packed.values().map(|w| w.packed_bytes()).sum();
            println!(
                "QAT: {} text linears served from the mmap ({:.2} GiB packed, {:.2}s); \
                 no weight copy is made",
                packed.len(),
                bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f64()
            );
            Some(packed)
        }
        _ => None,
    };
    if let Some(packed) = &packed_text {
        set_qat_skip(packed.keys().cloned().chain([
            "model.language_model.embed_tokens.weight".to_string(),
            "model.language_model.embed_tokens_per_layer.weight".to_string(),
        ]));
        // Both token tables load as file-backed views; drop their lazy f32
        // parameters before the store visits them.
        model.text_mut().shrink_ple_table(device);
        model.text_mut().shrink_embed_table(device);
        store = store.filter(packed_filter());
    }
    if std::env::var_os("ROCKET_PHASE_LOG").is_some() {
        eprintln!(
            "load stage [read_scales]: {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }
    // Per-channel int8 NPU path: the adapter packs the text linears while they
    // load, so their params are stubbed first (no float copy of the text body).
    let first_shared = cfg
        .text_config
        .num_hidden_layers
        .saturating_sub(cfg.text_config.num_kv_shared_layers);
    let npu_pack = match (qat.is_some(), qat_npu_threads()) {
        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        (true, Some(threads)) => {
            crate::rocket::init(threads)
                .map_err(|e| anyhow::anyhow!("NPU context creation failed: {e}"))?;
            model.text_mut().for_each_layer_projection_mut(|lin| {
                crate::gemma::layers::drop_linear_weight(lin, device);
            });
            if std::env::var_os("ROCKET_PHASE_LOG").is_some() {
                eprintln!(
                    "load stage [npu init + drop weights]: {:.1}s",
                    t0.elapsed().as_secs_f64()
                );
            }
            Some(first_shared)
        }
        _ => None,
    };
    if std::env::var_os("ROCKET_PHASE_LOG").is_some() {
        eprintln!(
            "load stage [scales read + npu init]: {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }
    let mut store = if packed_text.is_some() {
        // No QAT adapter here: it would unpack each weight before the filter
        // sees it. The packed weights are skipped, so the plain dtype chain is
        // all the remaining tensors need. Q8 only has to reach the (few)
        // unquantized linears, and there is no Q8 mapper pass in this mode, so
        // those load f32 rather than f16 (f16 weights with f32 activations
        // would hit flex's dtype check).
        let plain = if dtype == LoadDtype::Q8 {
            LoadDtype::F32
        } else {
            dtype
        };
        store.with_from_adapter(PyTorchToBurnAdapter.chain(LoadDtypeAdapter::new(device, plain)))
    } else {
        with_load_adapters(
            store,
            qat.as_ref(),
            scales.as_ref(),
            dtype,
            device,
            npu_pack,
        )
    };
    let result = model
        .load_from(&mut store)
        .with_context(|| format!("load {}", model_dir.display()))?;
    if let Some(mut packed) = packed_text.take() {
        let bound = bind_packed(&model, &mut packed);
        clear_qat_skip();
        if !packed.is_empty() {
            let sample: Vec<&String> = packed.keys().take(4).collect();
            anyhow::bail!(
                "{} mapped QAT linears matched no parameter (e.g. {sample:?})",
                packed.len()
            );
        }
        println!("QAT: {bound} text linears bound to their parameters");
    }
    if std::env::var_os("ROCKET_PHASE_LOG").is_some() {
        eprintln!(
            "load stage [load_from done]: {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }
    // KV-shared layers never compute K/V, so checkpoints may omit their
    // weights (the QAT export does; the bf16 one ships them anyway).
    // The QAT CPU path serves the token table as a file-backed view and stubs
    // its parameter (as the NPU path does); the file tensor is filtered out.
    let qat_table = crate::gemma::layers::qat_cpu_active();
    crate::util::store::check_load_report(&result, |name| {
        is_shared_kv_param(name, first_shared)
            || (qat_table
                && (name.ends_with("embed_tokens.weight")
                    || name.ends_with("embed_tokens_per_layer.weight")))
    })?;
    let tolerated = result.missing.len();
    if qat.is_some() {
        // Packed token tables are served as file-backed views of the mapped
        // checkpoint: row lookups touch only the rows used, and the pages stay
        // reclaimable instead of being an anonymous copy.
        let file: Option<Arc<crate::gemma::qat::PackedFile>> = mapped.clone().or_else(|| {
            crate::gemma::qat::PackedFile::open(&model_dir.join("model.safetensors"))
                .ok()
                .map(Arc::new)
        });
        let read_table = |store: &mut SafetensorsStore,
                          base: &str,
                          bits: u8|
         -> Result<crate::gemma::qat::PackedTable> {
            match &file {
                Some(file) => crate::gemma::qat::read_packed_table_mapped(file, base, bits)
                    .or_else(|e| {
                        println!("QAT: {base}: file-backed view unavailable ({e}); owned copy");
                        crate::gemma::qat::read_packed_table(store, base, bits)
                    }),
                None => crate::gemma::qat::read_packed_table(store, base, bits),
            }
        };
        let bits = qat
            .as_ref()
            .and_then(|q| q.bits_for("model.language_model.embed_tokens_per_layer"))
            .unwrap_or(4);
        let table = read_table(
            &mut store,
            "model.language_model.embed_tokens_per_layer",
            bits,
        )?;
        println!(
            "QAT: PLE table kept packed ({} bits, {:.2} GiB vs {:.2} GiB dequantized)",
            table.bits,
            table.mem_bytes() as f64 / (1u64 << 30) as f64,
            (table.rows * table.k * 4) as f64 / (1u64 << 30) as f64
        );
        model.text_mut().set_packed_ple(table);

        let bits = qat
            .as_ref()
            .and_then(|q| q.bits_for("model.language_model.embed_tokens"))
            .unwrap_or(2);
        let table = read_table(&mut store, "model.language_model.embed_tokens", bits)?;
        println!(
            "QAT: token table kept packed ({} bits, {:.2} GiB vs {:.2} GiB dequantized)",
            table.bits,
            table.mem_bytes() as f64 / (1u64 << 30) as f64,
            (table.rows * table.k * 4) as f64 / (1u64 << 30) as f64
        );
        // The eager table's dtype (the numerics the mode was validated with).
        let round = match dtype {
            LoadDtype::F16 | LoadDtype::Q8 => Some(DType::F16),
            LoadDtype::Bf16 => Some(DType::BF16),
            LoadDtype::F32 => None,
        };
        model.text_mut().set_packed_embed(table, round);
    }
    if std::env::var_os("ROCKET_PHASE_LOG").is_some() {
        eprintln!(
            "load stage [tables set]: {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }
    if !defer_towers {
        load_towers_with(
            &mut model,
            model_dir,
            &qat,
            &scales,
            crate::gemma::TowerSet::ALL,
            device,
        )?;
    }
    if let Ok(want) = std::env::var("DUMP_PARAM") {
        dump_param(&model, &want)?;
    }
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    if npu_pack.is_some() {
        anyhow::ensure!(
            qat_npu_plan(),
            "the QAT NPU path requires ROCKET_PLAN/--plan (the per-op QAT path is not implemented)"
        );
        crate::gemma::layers::set_npu_glue(true);
        let n = register_qat_npu(&model);
        pack_npu_head(&model);
        let (planned, total) = model.text_mut().register_plans();
        anyhow::ensure!(
            planned == total,
            "the QAT NPU path registered {planned}/{total} Gemma 4 plan layers"
        );
        println!("text: plan seam on {planned}/{total} layers (--plan auto)");
        if std::env::var_os("ROCKET_PHASE_LOG").is_some() {
            let g = |c: &std::sync::atomic::AtomicU64| {
                c.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9
            };
            eprintln!(
                "load phases (s, inside the adapter): bytes {:.1} unpack {:.1} pack {:.1}",
                g(&LOAD_BYTES_NS),
                g(&LOAD_UNPACK_NS),
                g(&LOAD_PACK_NS)
            );
        }
        crate::gemma::layers::set_npu_prefill_only(false);
        let (mut bytes, mut count) = (0usize, 0usize);
        if let Some(st) = crate::rocket::mem_stats() {
            bytes = st.weights_bytes;
        }
        count += n;
        let kind = if qat_npu_int4() { "int4/int8" } else { "int8" };
        println!(
            "NPU: {count} QAT linears resident as per-channel {kind} ({:.2} GiB BO); \
             prefill and decode on the NPU, no CPU copies",
            bytes as f64 / (1u64 << 30) as f64
        );
    }
    if let Some(scales) = &scales {
        if std::env::var("NO_SRQ").is_ok() {
            println!("QAT: SRQ disabled (NO_SRQ)");
        } else {
            let n = register_srq_scales(&model, scales);
            println!("QAT: SRQ activation rounding on {n} linears");
        }
    }
    if tolerated > 0 {
        println!("note: {tolerated} KV-shared layer weights absent (never used)");
    }
    println!(
        "loaded {} tensors{} in {:.2}s (resident {:.0} MiB anon)",
        result.applied.len(),
        match dtype {
            LoadDtype::F32 => " (f32 projections, f16 tables)",
            LoadDtype::F16 => " (f16 projections, f16 tables)",
            LoadDtype::Q8 => " (f16 load -> Q8 projections, f16 tables)",
            LoadDtype::Bf16 => " (native bf16)",
        },
        t0.elapsed().as_secs_f64(),
        rss_mib()
    );
    drop(store);
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
    let model = match dtype {
        // The packed QAT linears are already int8; a Q8 pass would materialize
        // every lazy parameter just to replace it.
        LoadDtype::Q8 if crate::gemma::layers::qat_cpu_active() => {
            println!("QAT: --quant q8 ignored for the packed weights (they are already int8)");
            model
        }
        LoadDtype::Q8 => quantize_gen(model)?,
        LoadDtype::F16 => {
            crate::gemma::layers::set_f16_weights(true);
            model
        }
        LoadDtype::Bf16 => {
            crate::gemma::layers::set_bf16_weights(true);
            model
        }
        LoadDtype::F32 => model,
    };
    crate::gemma::layers::set_model_dtype(dtype.tensor_dtype());
    Ok((model, cfg))
}

/// Load the Gemma 4 text backbone from a GGUF checkpoint with the same dtype
/// adapter as the safetensors path. Text-only (towers/QAT are safetensors).
fn load_gen_model_gguf(
    ckpt: &mut AnyCheckpoint,
    model_dir: &std::path::Path,
    dtype: LoadDtype,
    device: &Device,
    defer_towers: bool,
) -> Result<(GenRoot, Emb2Config)> {
    let cfg = Emb2Config::from_value(ckpt.config_json()?)?;
    let t0 = std::time::Instant::now();
    let mut model = GenRoot::new(&cfg.text_config, device);
    let adapter = PyTorchToBurnAdapter.chain(LoadDtypeAdapter::new(device, dtype));
    let result = ckpt.load_into_with(&mut model, Box::new(adapter))?;
    // KV-shared layers never compute K/V, so their weights may be absent (the
    // GGUF ships them anyway, in which case they load as unused).
    let first_shared = cfg
        .text_config
        .num_hidden_layers
        .saturating_sub(cfg.text_config.num_kv_shared_layers);
    crate::util::store::check_load_report(&result, |name| is_shared_kv_param(name, first_shared))?;
    println!(
        "loaded {} tensors from gguf in {:.2}s (resident {:.0} MiB anon)",
        result.applied.len(),
        t0.elapsed().as_secs_f64(),
        rss_mib()
    );
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
    let mut model = match dtype {
        LoadDtype::Q8 => quantize_gen(model)?,
        LoadDtype::F16 => {
            crate::gemma::layers::set_f16_weights(true);
            model
        }
        LoadDtype::Bf16 => {
            crate::gemma::layers::set_bf16_weights(true);
            model
        }
        LoadDtype::F32 => model,
    };
    crate::gemma::layers::set_model_dtype(dtype.tensor_dtype());
    if !defer_towers && let Some(mmproj) = find_mmproj(model_dir) {
        load_towers_mmproj(
            &mut model,
            model_dir,
            &mmproj,
            crate::gemma::TowerSet::ALL,
            device,
        )?;
    }
    Ok((model, cfg))
}

/// Find a `mmproj-*.gguf` (or plain `mmproj.gguf`) in `model_dir`.
fn find_mmproj(model_dir: &std::path::Path) -> Option<std::path::PathBuf> {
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

/// Load the requested tower halves from a Gemma 4 `mmproj-*.gguf`. The towers
/// always run in f32 (matching the safetensors path); QAT does not apply to GGUF.
fn load_towers_mmproj(
    model: &mut GenRoot,
    model_dir: &std::path::Path,
    mmproj: &std::path::Path,
    need: crate::gemma::TowerSet,
    device: &Device,
) -> Result<()> {
    let cfg =
        Emb2Config::from_value(crate::util::checkpoint::open_in_dir(model_dir)?.config_json()?)?;
    let mut ckpt = crate::util::checkpoint::AnyCheckpoint::Gguf(
        crate::util::checkpoint::GgufCheckpoint::open_mmproj_gemma4(mmproj)?,
    );
    let tower_dtype = LoadDtype::F32;
    if need.vision {
        let vision_cfg = cfg
            .vision_config
            .as_ref()
            .context("checkpoint has no vision_config")?;
        let vision_bounds = if vision_cfg.use_clipped_linears {
            read_bounds_mmproj(&mut ckpt, "v", vision_cfg.num_hidden_layers, &VISION_PAIRS)?
        } else {
            Default::default()
        };
        let t0 = std::time::Instant::now();
        let mut root = VisionRoot {
            model: VisionTowers::new(
                vision_cfg,
                &vision_bounds,
                cfg.text_config.hidden_size,
                device,
            ),
        };
        let adapter = PyTorchToBurnAdapter.chain(LoadDtypeAdapter::new(device, tower_dtype));
        let result = ckpt.load_into_with(&mut root, Box::new(adapter))?;
        crate::util::store::check_missing(&result, |_| false)?;
        println!(
            "towers: loaded vision from mmproj (f32, {} tensors) in {:.2}s \
             (resident {:.0} MiB anon)",
            result.applied.len(),
            t0.elapsed().as_secs_f64(),
            rss_mib()
        );
        model.set_vision_towers(root.model);
    }
    if need.audio {
        let audio_cfg = cfg
            .audio_config
            .as_ref()
            .context("checkpoint has no audio_config")?;
        let audio_bounds = if audio_cfg.use_clipped_linears {
            read_bounds_mmproj(&mut ckpt, "a", audio_cfg.num_hidden_layers, &AUDIO_PAIRS)?
        } else {
            Default::default()
        };
        let t0 = std::time::Instant::now();
        let mut root = AudioRoot {
            model: AudioTowers::new(
                audio_cfg,
                &audio_bounds,
                cfg.text_config.hidden_size,
                device,
            ),
        };
        let adapter = PyTorchToBurnAdapter.chain(LoadDtypeAdapter::new(device, tower_dtype));
        let result = ckpt.load_into_with(&mut root, Box::new(adapter))?;
        crate::util::store::check_missing(&result, |_| false)?;
        println!(
            "towers: loaded audio from mmproj (f32, {} tensors) in {:.2}s \
             (resident {:.0} MiB anon)",
            result.applied.len(),
            t0.elapsed().as_secs_f64(),
            rss_mib()
        );
        model.set_audio_towers(root.model);
    }
    Ok(())
}

/// (mmproj clip prefix, tower module name) for the Gemma 4 vision tower.
const VISION_PAIRS: [(&str, &str); 7] = [
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_out", "self_attn.o_proj"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
];

/// (mmproj clip prefix, tower module name) for the Gemma 4 audio tower.
const AUDIO_PAIRS: [(&str, &str); 10] = [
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

/// Clip bounds from the mmproj clip scalars, keyed `layers.{i}.{name}`.
fn read_bounds_mmproj(
    ckpt: &mut AnyCheckpoint,
    letter: &str,
    layers: usize,
    pairs: &[(&str, &str)],
) -> Result<std::collections::HashMap<String, ClipBounds>> {
    let mut bounds = std::collections::HashMap::new();
    for layer in 0..layers {
        for (clip, name) in pairs {
            let base = format!("{letter}.blk.{layer}.{clip}");
            let mut read = |suffix: &str| -> Result<f32> {
                let data = ckpt
                    .get_raw(&format!("{base}.{suffix}"), DType::F32)?
                    .ok_or_else(|| anyhow::anyhow!("missing clip scalar {base}.{suffix}"))?;
                let v: Vec<f32> = data.try_to_vec()?;
                v.first()
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("empty clip scalar {base}.{suffix}"))
            };
            bounds.insert(
                format!("layers.{layer}.{name}"),
                ClipBounds {
                    input_min: read("input_min")?,
                    input_max: read("input_max")?,
                    output_min: read("output_min")?,
                    output_max: read("output_max")?,
                },
            );
        }
    }
    Ok(bounds)
}

/// QAT scale records by module path.
pub type QatScales = std::collections::HashMap<String, crate::gemma::qat::ModuleScales>;
/// Attach the per-dtype adapters shared by the main and towers-only load passes.
fn with_load_adapters(
    store: SafetensorsStore,
    qat: Option<&crate::gemma::qat::QatConfig>,
    scales: Option<&std::sync::Arc<QatScales>>,
    dtype: LoadDtype,
    device: &Device,
    npu_pack: Option<usize>,
) -> SafetensorsStore {
    match qat {
        Some(qat) => store.with_from_adapter(
            QatAdapter {
                qat: std::sync::Arc::new(qat.clone()),
                scales: scales.expect("QAT scales").clone(),
                dtype,
                npu_pack,
            }
            .chain(LoadDtypeAdapter::new(device, dtype).with_f32_tables(dtype == LoadDtype::F32))
            .chain(PyTorchToBurnAdapter),
        ),
        None => store
            .with_from_adapter(PyTorchToBurnAdapter.chain(LoadDtypeAdapter::new(device, dtype))),
    }
}

/// Load the requested tower halves into `model` (a no-op for halves already
/// present). Deferred serving calls this on the first media request with only
/// the halves that request needs; it re-reads the QAT scales, which are not kept
/// after the initial load.
#[telemetry::instrument(
    name = "towers.load",
    skip_all,
    fields(vision = need.vision, audio = need.audio)
)]
pub fn load_towers(
    model: &mut GenRoot,
    model_dir: &std::path::Path,
    device: &Device,
    need: crate::gemma::TowerSet,
) -> Result<()> {
    let need = need.without(model.towers_loaded());
    if need.is_empty() {
        return Ok(());
    }
    if let Some(mmproj) = find_mmproj(model_dir) {
        return load_towers_mmproj(model, model_dir, &mmproj, need, device);
    }
    let cfg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let qat = crate::gemma::qat::QatConfig::from_json(&cfg_json)?;
    let scales = match &qat {
        Some(_) if qat_cpu_mode() => {
            let file = crate::gemma::qat::PackedFile::open(&model_dir.join("model.safetensors"))?;
            Some(std::sync::Arc::new(crate::gemma::qat::read_scales_mapped(
                &file,
            )?))
        }
        Some(_) => {
            let mut store = SafetensorsStore::from_file(model_dir.join("model.safetensors"))
                .allow_partial(true);
            Some(std::sync::Arc::new(crate::gemma::qat::read_scales(
                &mut store,
            )?))
        }
        None => None,
    };
    load_towers_with(model, model_dir, &qat, &scales, need, device)?;
    Ok(())
}

/// Temporary roots for the towers-only load: wrapping each half in a `model`
/// field makes the file's `model.` prefix match the module tree without key
/// remapping (the QAT scales are keyed by the full module path).
#[derive(Module, Debug)]
struct VisionRoot {
    model: VisionTowers,
}

#[derive(Module, Debug)]
struct AudioRoot {
    model: AudioTowers,
}

/// The shared towers pass (eager and deferred): build each requested half, load
/// it and register its QAT SRQ scales.
fn load_towers_with(
    model: &mut GenRoot,
    model_dir: &std::path::Path,
    qat: &Option<crate::gemma::qat::QatConfig>,
    scales: &Option<std::sync::Arc<QatScales>>,
    need: crate::gemma::TowerSet,
    device: &Device,
) -> Result<()> {
    let need = need.without(model.towers_loaded());
    if need.is_empty() {
        return Ok(());
    }
    let cfg = Emb2Config::from_file(&model_dir.join("config.json"))?;
    let mapped = if qat.is_some() && qat_cpu_mode() {
        Some(Arc::new(crate::gemma::qat::PackedFile::open(
            &model_dir.join("model.safetensors"),
        )?))
    } else {
        None
    };
    if need.vision {
        let vision_cfg = cfg
            .vision_config
            .as_ref()
            .context("checkpoint has no vision_config")?;
        // Only checkpoints trained with clipped linears carry the bound scalars
        // (the QAT export sets `use_clipped_linears: false` and has none).
        let vision_bounds = if vision_cfg.use_clipped_linears {
            read_clip_bounds(
                model_dir,
                "model.vision_tower.encoder.layers",
                &VISION_LINEAR_NAMES,
                vision_cfg.num_hidden_layers,
            )?
        } else {
            Default::default()
        };
        let t0 = std::time::Instant::now();
        let mut root = VisionRoot {
            model: VisionTowers::new(
                vision_cfg,
                &vision_bounds,
                cfg.text_config.hidden_size,
                device,
            ),
        };
        // The towers compute with plain `Linear` forwards and were validated in
        // f32; the text body's dtype (f16/bf16/q8) does not apply to them.
        // Loading them in the model dtype made every media request panic on
        // dtype-mixed ops, so they always load f32.
        let applied = load_tower_half(
            &mut root,
            "vision",
            model_dir,
            qat,
            scales,
            device,
            mapped.as_ref(),
            "model.vision_tower.",
        )?;
        println!(
            "towers: loaded vision (f32, {applied} tensors) in {:.2}s \
             (resident {:.0} MiB anon)",
            t0.elapsed().as_secs_f64(),
            rss_mib()
        );
        model.set_vision_towers(root.model);
    }
    if need.audio {
        let audio_cfg = cfg
            .audio_config
            .as_ref()
            .context("checkpoint has no audio_config")?;
        let audio_bounds = if audio_cfg.use_clipped_linears {
            read_clip_bounds(
                model_dir,
                "model.audio_tower.layers",
                &AUDIO_LINEAR_NAMES,
                audio_cfg.num_hidden_layers,
            )?
        } else {
            Default::default()
        };
        let t0 = std::time::Instant::now();
        let mut root = AudioRoot {
            model: AudioTowers::new(
                audio_cfg,
                &audio_bounds,
                cfg.text_config.hidden_size,
                device,
            ),
        };
        let applied = load_tower_half(
            &mut root,
            "audio",
            model_dir,
            qat,
            scales,
            device,
            mapped.as_ref(),
            "model.audio_tower.",
        )?;
        println!(
            "towers: loaded audio (f32, {applied} tensors) in {:.2}s \
             (resident {:.0} MiB anon)",
            t0.elapsed().as_secs_f64(),
            rss_mib()
        );
        model.set_audio_towers(root.model);
    }
    Ok(())
}

/// One tower half's store pass and SRQ registration. The pass sees the whole
/// checkpoint; only this half's parameters are in the tree, so a missing one is
/// an error and the other half's tensors report as unused.
#[telemetry::instrument(
    name = "towers.half",
    skip_all,
    fields(half = part, tensors = tracing::field::Empty)
)]
#[allow(clippy::too_many_arguments)]
fn load_tower_half<M: ModuleSnapshot + burn::module::Module>(
    root: &mut M,
    part: &str,
    model_dir: &std::path::Path,
    qat: &Option<crate::gemma::qat::QatConfig>,
    scales: &Option<std::sync::Arc<QatScales>>,
    device: &Device,
    mapped: Option<&Arc<crate::gemma::qat::PackedFile>>,
    prefix: &str,
) -> Result<usize> {
    let tower_dtype = LoadDtype::F32;
    let mut packed = match (mapped, qat.as_ref(), scales.as_deref()) {
        (Some(file), Some(qat), Some(scales)) => {
            let t = std::time::Instant::now();
            let packed = build_packed(file, qat, scales, prefix)?;
            let bytes: usize = packed.values().map(|w| w.packed_bytes()).sum();
            println!(
                "QAT: {} {part} linears served from the mmap ({:.2} GiB packed, {:.2}s)",
                packed.len(),
                bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f64()
            );
            Some(packed)
        }
        _ => None,
    };
    if let Some(packed) = &packed {
        set_qat_skip(packed.keys().cloned());
    }
    let store =
        SafetensorsStore::from_file(model_dir.join("model.safetensors")).allow_partial(true);
    let mut store = if packed.is_some() {
        store.filter(packed_filter()).with_from_adapter(
            PyTorchToBurnAdapter.chain(LoadDtypeAdapter::new(device, tower_dtype)),
        )
    } else {
        with_load_adapters(
            store,
            qat.as_ref(),
            scales.as_ref(),
            tower_dtype,
            device,
            None,
        )
    };
    let result = root
        .load_from(&mut store)
        .with_context(|| format!("load {part} towers from {}", model_dir.display()))?;
    if let Some(mut p) = packed.take() {
        let bound = bind_packed(root, &mut p);
        clear_qat_skip();
        if !p.is_empty() {
            let sample: Vec<&String> = p.keys().take(4).collect();
            anyhow::bail!(
                "{} mapped QAT {part} linears matched no parameter (e.g. {sample:?})",
                p.len()
            );
        }
        println!("QAT: {bound} {part} linears bound to their parameters");
    }
    crate::util::store::check_missing(&result, |_| false)?;
    // The towers sit behind a `#[module(skip)]` field, so the main pass's
    // visitor cannot see them: their SRQ scales are registered here (through
    // the `model` wrapper so the paths match the checkpoint keys).
    if let Some(scales) = scales
        && std::env::var("NO_SRQ").is_err()
    {
        let n = register_srq_scales(root, scales);
        println!("QAT: SRQ activation rounding on {n} {part} tower linears");
    }
    let applied = result.applied.len();
    tracing::Span::current().record("tensors", applied);
    Ok(applied)
}

/// The projection module paths `--quant q8` keeps Q8-resident (text only; the
/// towers always stay f32).
fn projection_group() -> Result<burn::module::ParamGroup> {
    crate::util::quant::param_group(
        r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|per_layer_model_projection|per_layer_input_gate|per_layer_projection)\.weight$",
    )
}

/// Q8-resident projections (Q8_0: symmetric int8, 32-value blocks, f16 scales),
/// applied after loading; `lin` dequantizes each weight per call.
pub fn quantize_gen(model: GenRoot) -> Result<GenRoot> {
    use crate::util::quant::LowRam;
    let t0 = std::time::Instant::now();
    let mut mapper = LowRam::new(vec![projection_group()?], Vec::new(), None);
    let model = model.map(&mut mapper);
    crate::gemma::layers::set_quantized(true);
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
    println!(
        "Q8-resident projections in {:.2}s (resident {:.0} MiB anon)",
        t0.elapsed().as_secs_f64(),
        rss_mib()
    );
    Ok(model)
}

/// Transposed, tied LM head `[hidden, vocab]` for the logits path, in the
/// projections' dtype (f32 parity; f16 in q8/f16 mode; native bf16). QAT
/// checkpoints build it from the packed token table, so it is the only
/// full-size table copy (the `[vocab, hidden]` table stays packed).
pub fn build_lm_head(text: &GenTextModel, dtype: DType, device: &Device) -> Tensor<2> {
    use burn::tensor::{bf16, f16};
    // The head already lives on the NPU (`pack_npu_head`): `logits` never reads
    // this tensor, so do not materialize the 1.3 GiB dense table.
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    if crate::gemma::layers::npu_head().is_some() {
        return Tensor::<2>::zeros([1, 1], (device, dtype));
    }
    // The CPU mmap path computes the logits straight from the packed table.
    if text.packed_embed().is_some() && crate::gemma::layers::qat_cpu_active() {
        return Tensor::<2>::zeros([1, 1], (device, dtype));
    }
    if let Some(table) = text.packed_embed() {
        let shape = [table.k, table.rows];
        let data = match dtype {
            DType::F16 => TensorData::new(table.dequantize_transposed(f16::from_f32), shape),
            DType::BF16 => TensorData::new(table.dequantize_transposed(bf16::from_f32), shape),
            DType::F32 => TensorData::new(table.dequantize_transposed(|v| v), shape),
            _ => TensorData::new(table.dequantize_transposed(|v| v), shape).convert_dtype(dtype),
        };
        return Tensor::<2>::from_data(data, (device, dtype));
    }
    text.embed_table()
        .val()
        .cast(dtype)
        .swap_dims(0, 1)
        .to_device(device)
}

fn rss_mib() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("RssAnon:") {
            return v
                .trim()
                .trim_end_matches(" kB")
                .parse::<f64>()
                .unwrap_or(0.0)
                / 1024.0;
        }
    }
    0.0
}

// ---------------------------------------------------------------------------
// QAT (pre-quantized) checkpoints
// ---------------------------------------------------------------------------

/// Unpacks packed INT2/INT4/INT8 weights (and `embedding_quantized` tables) into
/// ordinary float tensors while the store applies them, so the model tree sees
/// the same `Linear`/`Embedding` fields as for a bf16 checkpoint.
pub struct QatAdapter {
    qat: std::sync::Arc<crate::gemma::qat::QatConfig>,
    scales: std::sync::Arc<std::collections::HashMap<String, crate::gemma::qat::ModuleScales>>,
    dtype: LoadDtype,
    /// `Some(first_shared_layer)` packs the text linears as per-channel int8 NPU
    /// weights instead of dequantizing them (see [`set_qat_npu`]).
    npu_pack: Option<usize>,
}

/// Load-phase counters of the QAT NPU pack (nanoseconds): tensor bytes, code
/// unpack, `pack_qat` (BO scatter). Printed with `ROCKET_PHASE_LOG=1`.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
static LOAD_BYTES_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
static LOAD_UNPACK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
static LOAD_PACK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl ModuleAdapter for QatAdapter {
    fn adapt(&self, tensor: PackTensor, _ctx: ModuleContext<'_>) -> PackTensor {
        use crate::gemma::qat::{dequantize_weight, values_per_byte};
        use burn_store::burn_pack::Shape;

        let name = tensor.name.clone();
        let (target_name, module_path) = if let Some(p) = name.strip_suffix(".embedding_quantized")
        {
            (format!("{p}.weight"), p.to_string())
        } else if let Some(p) = name.strip_suffix(".weight") {
            (name.clone(), p.to_string())
        } else {
            // scale tensors and other auxiliaries: no target parameter
            return tensor;
        };
        // The packed token tables stay packed (rows are dequantized on lookup;
        // the token table's only materialized copy is the transposed LM head).
        if module_path.ends_with("embed_tokens_per_layer") || module_path.ends_with("embed_tokens")
        {
            use burn_store::burn_pack::Shape;
            return bridge::map_data(tensor, target_name, DType::F32, Shape::new([1, 1]), |_| {
                TensorData::new(vec![0.0f32], [1, 1])
            });
        }
        let Some(bits) = self.qat.bits_for(&module_path) else {
            return tensor;
        };
        let Some(scales) = self.scales.get(&module_path) else {
            return tensor;
        };
        let dims: Vec<usize> = tensor.shape.clone().into();
        let (rows, packed_k) = match dims.as_slice() {
            [r, k] => (*r, *k),
            _ => return tensor,
        };
        let k = packed_k * values_per_byte(bits);
        #[cfg(all(feature = "npu", target_arch = "aarch64"))]
        if let Some(first_shared) = self.npu_pack
            && is_qat_npu_projection(&module_path)
        {
            assert!(
                matches!(bits, 2 | 4 | 8)
                    && scales.in_scale > 0.0
                    && scales.weight_scale.len() == rows,
                "{module_path}: not packable as a per-channel int8 NPU weight \
                 ({bits}-bit, in_scale {}, {} scales for {rows} rows)",
                scales.in_scale,
                scales.weight_scale.len()
            );
            // KV-shared layers never use their k/v: stub them without packing.
            let skip = is_shared_kv_param(&name, first_shared);
            let scales = scales.clone();
            let path = module_path.clone();
            return bridge::map_data(
                tensor,
                target_name,
                DType::F32,
                Shape::new([1, 1]),
                move |data| {
                    if !skip {
                        let t_a = std::time::Instant::now();
                        let bytes: Vec<u8> = if data.dtype() == DType::U8 {
                            data.try_to_vec().expect("packed u8")
                        } else {
                            data.try_to_vec::<i8>()
                                .expect("packed i8")
                                .into_iter()
                                .map(|v| v as u8)
                                .collect()
                        };
                        let t_b = std::time::Instant::now();
                        let codes = crate::gemma::qat::unpack_codes(&bytes, bits, rows, k);
                        let t_c = std::time::Instant::now();
                        let id = if qat_npu_int4() && matches!(bits, 2 | 4) {
                            crate::rocket::pack_qat4(
                                &codes,
                                scales.weight_scale.clone(),
                                rows,
                                k,
                                scales.in_scale,
                                scales.out_scale,
                            )
                        } else {
                            crate::rocket::pack_qat(
                                &codes,
                                scales.weight_scale.clone(),
                                rows,
                                k,
                                scales.in_scale,
                                scales.out_scale,
                            )
                        };
                        let t_d = std::time::Instant::now();
                        for (c, d) in [
                            (&LOAD_BYTES_NS, t_b - t_a),
                            (&LOAD_UNPACK_NS, t_c - t_b),
                            (&LOAD_PACK_NS, t_d - t_c),
                        ] {
                            c.fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        crate::gemma::layers::stash_qat_packed(path.clone(), id);
                    }
                    TensorData::new(vec![0.0f32], [1, 1])
                },
            );
        }
        let target = match self.dtype {
            LoadDtype::F32 => DType::F32,
            LoadDtype::F16 | LoadDtype::Q8 => DType::F16,
            LoadDtype::Bf16 => DType::BF16,
        };
        let scales = scales.clone();
        let shape = Shape::new([rows, k]);
        bridge::map_data(tensor, target_name, target, shape, move |data| {
            let bytes: Vec<u8> = if data.dtype() == DType::U8 {
                data.try_to_vec().expect("packed u8")
            } else {
                data.try_to_vec::<i8>()
                    .expect("packed i8")
                    .into_iter()
                    .map(|v| v as u8)
                    .collect()
            };
            let w = dequantize_weight(&bytes, bits, rows, k, &scales);
            TensorData::new(w, [rows, k]).convert_dtype(target)
        })
    }

    fn get_alternative_param_name(&self, param_name: &str, container_type: &str) -> Option<String> {
        // Quantized embedding tables are stored as `embedding_quantized`.
        if param_name == "weight" && container_type == "Struct:Embedding" {
            return Some("embedding_quantized".to_string());
        }
        None
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(Self {
            qat: self.qat.clone(),
            scales: self.scales.clone(),
            dtype: self.dtype,
            npu_pack: self.npu_pack,
        })
    }
}

/// Register the SRQ scales of every quantized linear, keyed by the weight's
/// `ParamId` (the visitor path matches the checkpoint's module paths).
fn register_srq_scales<M: burn::module::Module>(
    model: &M,
    scales: &std::collections::HashMap<String, crate::gemma::qat::ModuleScales>,
) -> usize {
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
    let mut paths = Paths::default();
    model.visit(&mut paths);
    if std::env::var("DUMP_SRQ").is_ok() {
        eprintln!(
            "debug: {} param paths, {} scale keys",
            paths.out.len(),
            scales.len()
        );
        for (p, _) in paths.out.iter().take(6) {
            eprintln!("  param: {p}");
        }
        for k in scales.keys().take(6) {
            eprintln!("  scale: {k}");
        }
    }
    let mut n = 0;
    for (path, id) in paths.out {
        // The visitor's stack ends at the parameter itself (`...q_proj.weight`).
        let key = path.strip_suffix(".weight").unwrap_or(&path);
        if let Some(s) = scales.get(key)
            && (s.in_scale != 0.0 || s.out_scale != 0.0)
        {
            crate::gemma::layers::register_srq(id, s.in_scale, s.out_scale);
            n += 1;
        }
    }
    n
}

/// Pack the tied LM head (the 2-bit `embed_tokens` table, per-row scales) as a
/// resident per-channel int8 NPU weight. The checkpoint's `lm_head` activation
/// scales are 0 (uncalibrated, like the reference), so the NPU matmul scales the
/// single final hidden row dynamically.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn pack_npu_head(model: &GenRoot) {
    let Some(table) = model.text().packed_embed() else {
        return;
    };
    if table.blocks != 1 {
        println!(
            "NPU: lm_head not packed (table has {} scale blocks)",
            table.blocks
        );
        return;
    }
    let t0 = std::time::Instant::now();
    let codes =
        crate::gemma::qat::unpack_codes(table.data.as_slice(), table.bits, table.rows, table.k);
    let id = if qat_npu_int4() {
        crate::rocket::pack_qat4(&codes, table.scales.clone(), table.rows, table.k, 0.0, 0.0)
    } else {
        crate::rocket::pack_qat(&codes, table.scales.clone(), table.rows, table.k, 0.0, 0.0)
    };
    crate::gemma::layers::set_npu_head(id);
    println!(
        "NPU: tied lm_head [{} x {}] resident as per-channel {} in {:.2}s",
        table.rows,
        table.k,
        if qat_npu_int4() { "int4" } else { "int8" },
        t0.elapsed().as_secs_f64()
    );
}

/// Bind the weights the adapter packed (by module path) to their `ParamId`s so
/// `lin` routes them to the NPU. Returns the number bound.
#[cfg(all(feature = "npu", target_arch = "aarch64"))]
fn register_qat_npu<M: burn::module::Module>(model: &M) -> usize {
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
    let mut packed = crate::gemma::layers::take_qat_packed();
    let mut paths = Paths::default();
    model.visit(&mut paths);
    let mut n = 0;
    for (path, id) in paths.out {
        let key = path.strip_suffix(".weight").unwrap_or(&path);
        if let Some(wid) = packed.remove(key) {
            crate::gemma::layers::register_npu_weight_id(id, wid);
            n += 1;
        }
    }
    if !packed.is_empty() {
        println!(
            "warning: {} packed QAT weights matched no parameter (e.g. {:?})",
            packed.len(),
            packed.keys().next()
        );
    }
    n
}

/// `model.language_model.layers.{i}.self_attn.{k_proj,k_norm,v_proj,v_norm}` for
/// a KV-shared layer (never used by the forward).
fn is_shared_kv_param(name: &str, first_shared: usize) -> bool {
    let Some(rest) = name.strip_prefix("model.language_model.layers.") else {
        return false;
    };
    let Some((idx, tail)) = rest.split_once('.') else {
        return false;
    };
    let Ok(i) = idx.parse::<usize>() else {
        return false;
    };
    i >= first_shared
        && [
            "self_attn.k_proj",
            "self_attn.k_norm",
            "self_attn.v_proj",
            "self_attn.v_norm",
        ]
        .iter()
        .any(|p| tail.starts_with(p))
}

/// Debug: dump one loaded parameter as raw f32 + dims (compare with the
/// reference's dequantized weights).
fn dump_param(model: &GenRoot, want: &str) -> Result<()> {
    use burn::module::{ModuleVisitor, Param};

    #[derive(Default)]
    struct Find<'a> {
        stack: Vec<String>,
        want: &'a str,
        found: Option<(String, Vec<usize>, Vec<f32>)>,
    }
    impl ModuleVisitor for Find<'_> {
        fn enter_module(&mut self, name: &str, _ct: &str) {
            self.stack.push(name.to_string());
        }
        fn exit_module(&mut self, _name: &str, _ct: &str) {
            self.stack.pop();
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let path = self.stack.join(".");
            if self.found.is_none() && path.contains(self.want) {
                let dims: Vec<usize> = param.val().dims().to_vec();
                let values: Vec<f32> = param
                    .val()
                    .cast(DType::F32)
                    .into_data()
                    .try_to_vec()
                    .expect("f32");
                self.found = Some((path, dims, values));
            }
        }
    }
    let mut find = Find {
        want,
        ..Default::default()
    };
    model.visit(&mut find);
    let (path, dims, values) = find
        .found
        .ok_or_else(|| anyhow::anyhow!("no param matching {want}"))?;
    let out = std::env::var("DUMP_PARAM_OUT").unwrap_or_else(|_| "/tmp/param.bin".into());
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&out, &bytes)?;
    println!("dumped {path} {dims:?} ({} values) to {out}", values.len());
    Ok(())
}
