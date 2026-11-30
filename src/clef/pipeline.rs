//! `ClefModel`: tokenizer + layer-streamed thinker + `JointSchemaHead`, answering one
//! Jev/SystemOne request (`systemone` in the release's `joint_schema_model.py`).

use super::answer::{probabilities, systemone_answer};
use super::audio::AudioTower;
use super::autoround_store::ShardStore;
use super::encode::{EncodedRecord, encode_request};
use super::engine::{self, ClefStore, LayerEngine};
use super::head::{ClefHead, LmHeadFile};
use super::media::{MediaFeatures, TowerOutputs, rope_index};
use super::model::{Backbone, ForwardOpts, RecordRef};
use super::pack::{Manifest, PackDir};
use super::request::ClefRequest;
use super::vision::{TowerDevice, VisionTower};
use crate::util::plan::PlanSwitch;
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

/// The thinker engine actually built (`ROCKET_CLEF_EMU=1` turns any placement into `Emu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineKind {
    Cpu,
    Emu,
    Npu,
}

/// Where the thinker's heavy math runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClefDevice {
    /// f32 on the CPU (the phase 3-5 path).
    Cpu,
    /// int8 g128 W8A8 on the NPU with streamed experts (a pack, aarch64 `npu` builds).
    Npu,
}

/// A lazily opened tower with the stamp of its last use (`--unload-idle`).
struct LazySlot<T> {
    tower: Option<Arc<T>>,
    last_used: Option<Instant>,
}

impl<T> Default for LazySlot<T> {
    fn default() -> Self {
        Self {
            tower: None,
            last_used: None,
        }
    }
}

impl<T> LazySlot<T> {
    /// The resident tower, refreshing its last-use stamp.
    fn get(&mut self) -> Option<Arc<T>> {
        let tower = self.tower.as_ref()?;
        self.last_used = Some(Instant::now());
        Some(tower.clone())
    }

    /// Install a freshly opened tower (the caller's load counts as a use).
    fn install(&mut self, tower: Arc<T>) {
        self.tower = Some(tower);
        self.last_used = Some(Instant::now());
    }

    /// Refresh the stamp after a long request actually used the tower (the
    /// idle window counts from the end of the use, not its start).
    fn touch(&mut self) {
        if self.tower.is_some() {
            self.last_used = Some(Instant::now());
        }
    }

    /// Drop the tower regardless of idleness (`ROCKET_CLEF_TOWER_RELEASE`).
    fn take(&mut self) -> Option<Arc<T>> {
        self.last_used = None;
        self.tower.take()
    }

    /// Drop the tower when it has been idle for at least `timeout`.
    fn take_if_idle(&mut self, timeout: Duration) -> Option<Arc<T>> {
        let idle = self.tower.is_some() && self.last_used.is_some_and(|t| t.elapsed() >= timeout);
        if idle { self.take() } else { None }
    }
}

pub struct ClefModel {
    pub backbone: Backbone,
    pub head: ClefHead,
    pub lm_head: LmHeadFile,
    tokenizer: Tokenizer,
    opts: ForwardOpts,
    pool: rayon::ThreadPool,
    /// The checkpoint directory (the vision tower opens its shards from it, lazily).
    dir: PathBuf,
    tower_device: TowerDevice,
    /// The vision tower, opened by the first request with images.
    vision: Mutex<LazySlot<VisionTower>>,
    /// The directory holds `thinker.visual.*` tensors (a clef-pack does not).
    images_supported: bool,
    /// The audio tower, opened by the first request with audio (or a soundtrack in use);
    /// lazy and independent of the vision tower.
    audio: Mutex<LazySlot<AudioTower>>,
    /// The directory holds `thinker.audio_tower.*` tensors (a clef-pack does not).
    audio_supported: bool,
    /// `ROCKET_CLEF_TOWER_RELEASE=1`: drop a tower's resident NPU weights (BOs) after
    /// each request instead of keeping them for the process lifetime. The tower is
    /// reopened lazily on the next request of that modality; off by default because
    /// packing vision (~1.07 GiB) + audio (~1.2 GiB) costs seconds.
    tower_release: bool,
    /// The thinker engine built in `load_kind` (mirrors the backbone's engine); part of
    /// the prefix K/V cache's variant key.
    engine_kind: EngineKind,
    /// The engine's attention placement (`None` on the plain CPU path); also part of the
    /// cache's variant key.
    attn: Option<engine::AttnDevice>,
}

impl std::fmt::Debug for ClefModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClefModel")
            .field("layers", &self.backbone.cfg.layers)
            .field("threads", &self.opts.threads)
            .finish_non_exhaustive()
    }
}

/// One answered request.
#[derive(Debug)]
pub struct Answered {
    /// `{"model", "answers", "usage"}`.
    pub response: Value,
    /// `usage.input_tokens`.
    pub tokens: usize,
    pub questions: usize,
    /// Per question (request order): id and the softmax probability of each option.
    pub probabilities: Vec<(String, BTreeMap<String, f64>)>,
}

/// NPU workers of the vision tower's contexts (`ROCKET_CLEF_TOWER_THREADS`, default 3 = the
/// part's cores).
fn tower_threads() -> usize {
    std::env::var("ROCKET_CLEF_TOWER_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| (1..=8).contains(&n))
        .unwrap_or(3)
}

/// Worker threads of the private pools: the machine's cores, at most 8.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8)
}

/// The `clef model opened in ...` line: the load time, the process's resident split
/// (`/proc/self/status`) and the engine's resident device bytes, which no `/proc`
/// resident field counts on this kernel.
pub fn opened_line(seconds: f64, bo_bytes: usize) -> String {
    let rss = crate::util::mem::rss();
    format!(
        "clef model opened in {seconds:.1}s ({:.0} MiB anon, {:.0} MiB file, {:.0} MiB shmem; \
         npu_bo {:.0} MiB)",
        rss.anon_mib,
        rss.file_mib,
        rss.shmem_mib,
        crate::util::mem::bytes_to_mib(bo_bytes)
    )
}

/// `ROCKET_CLEF_TOWER_RELEASE=1` drops a tower's resident NPU weights after each
/// request (off by default: the next request of that modality reopens/repacks it).
fn tower_release_from_env() -> bool {
    std::env::var("ROCKET_CLEF_TOWER_RELEASE").is_ok_and(|v| v == "1")
}

/// A cache failure is a warning: the model still serves uncached.
fn warn_kv(why: &str) {
    let line = format!("kv cache: disabled ({why}); serving without a cache");
    eprintln!("{line}");
    tracing::warn!("{line}");
}

/// SHA-256 of the checkpoint identity, WITHOUT hashing the 66 GiB of weights. The
/// fingerprint helper is shared by every family; a Clef pack adds its manifest.
pub(super) fn thinker_fingerprint(dir: &Path) -> Result<String> {
    let extra: &[&str] = if PackDir::is_pack(dir) {
        &["manifest.json"]
    } else {
        &[]
    };
    crate::util::kv_cache::model_fingerprint(dir, extra)
}

impl ClefModel {
    /// Open a Clef-Omni checkpoint directory (`config.json`, the 15 BF16 shards,
    /// `joint_head.safetensors`, `tokenizer.json`). The thinker's weights stay on disk
    /// and stream per layer; only the head (~436 MB f32) is resident. The plan seam
    /// follows the process environment (`ROCKET_PLAN`, or Clef's `ROCKET_CLEF_PLAN`).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with(dir, default_threads())
    }

    pub fn load_with(dir: &Path, threads: usize) -> Result<Self> {
        let plan = crate::util::plan::resolve(None, crate::family::Family::Clef);
        Self::load_placed(dir, threads, ClefDevice::Cpu, plan)
    }

    /// Like [`ClefModel::load_with`] with the thinker placed on `device` and the
    /// `--plan` switch `plan` (see [`crate::util::plan`]).
    /// `ROCKET_CLEF_EMU=1` selects the host emulation of the NPU path on any host
    /// (a test/diagnostic knob; it needs a pack and overrides `device`).
    pub fn load_placed(
        dir: &Path,
        threads: usize,
        device: ClefDevice,
        plan: PlanSwitch,
    ) -> Result<Self> {
        let kind = if engine::emu_from_env() {
            EngineKind::Emu
        } else if device == ClefDevice::Npu {
            EngineKind::Npu
        } else {
            EngineKind::Cpu
        };
        Self::load_kind(dir, threads, kind, plan)
    }

    /// Load with an explicit thinker engine and plan seam switch.
    pub fn load_kind(
        dir: &Path,
        threads: usize,
        kind: EngineKind,
        plan: PlanSwitch,
    ) -> Result<Self> {
        // A layer's scratch buffers are several MiB each and short-lived; keep
        // glibc from raising its mmap threshold and retaining them (~450 MiB
        // across a 48-layer pass).
        if crate::util::mem::pin_mmap_threshold() {
            println!(
                "clef: glibc mmap threshold pinned to 128 KiB (layer buffers are not retained)"
            );
        }
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
        // The cache's variant key must describe the same engine `build_engine` builds.
        let attn = if kind == EngineKind::Cpu {
            None
        } else {
            Some(engine::attn_device_from_env()?)
        };
        // A `clef-pack` directory (manifest.json) streams repacked int8 experts; the
        // AutoRound checkpoint itself (quantized expert tensors in the shard index) is
        // read as stored; the BF16 checkpoint is the CPU-only oracle path.
        let is_pack = PackDir::is_pack(dir);
        let is_autoround = !is_pack && ShardStore::is_autoround(dir);
        if kind != EngineKind::Cpu && !is_pack && !is_autoround {
            anyhow::bail!(
                "the NPU/emulated Clef path needs the int8 AutoRound checkpoint \
                 (moeshawky/clef-omni-int8-autoround) or a clef-pack directory; {} is neither",
                dir.display()
            );
        }
        let (backbone, lm_head) = if is_pack || is_autoround {
            // The AutoRound store is opened once and shared with the thinker engine: a
            // second copy would parse the 6.4 MB index and every shard's tensor table
            // again (~20-35 MB of heap).
            let shared: Option<Arc<ShardStore>> = if is_autoround {
                Some(Arc::new(
                    ShardStore::open(dir).context("open the AutoRound shards")?,
                ))
            } else {
                None
            };
            let mut backbone = if is_pack {
                Backbone::open_pack(dir).context("open the clef pack")?
            } else {
                Backbone::open_autoround_with(dir, Arc::clone(shared.as_ref().unwrap()))
                    .context("open the AutoRound shards")?
            };
            let layers = backbone.cfg.layers;
            if kind != EngineKind::Cpu {
                let shared: Option<Arc<dyn ClefStore>> = shared.map(|s| s as Arc<dyn ClefStore>);
                let engine =
                    build_engine(dir, &backbone.cfg, threads, kind == EngineKind::Emu, shared)?;
                eprintln!("clef: thinker engine: {}", engine.label());
                let slots = engine.dense().is_some_and(|d| d.supports_plan());
                let built = backbone.set_engine(engine, plan);
                clef_seam_line(plan, layers, slots, built, kind);
            } else {
                clef_seam_line(plan, layers, false, 0, kind);
            }
            let lm_head = if is_pack {
                let lm = Manifest::read(dir)?.lm_head;
                LmHeadFile::from_file(&dir.join(&lm.file), &lm.tensor)
                    .context("open the pack's lm_head")?
            } else {
                LmHeadFile::open(dir).context("open thinker.lm_head.weight")?
            };
            (backbone, lm_head)
        } else {
            let backbone = Backbone::open(dir).context("open the thinker shards")?;
            // The BF16 layer-streamed path has no engine, so it has no slots either.
            clef_seam_line(plan, backbone.cfg.layers, false, 0, EngineKind::Cpu);
            (
                backbone,
                LmHeadFile::open(dir).context("open thinker.lm_head.weight")?,
            )
        };
        let head = ClefHead::load(dir).context("load joint_head.safetensors")?;
        let opts = ForwardOpts {
            threads: threads.max(1),
            keep_final_hidden: false,
            ..ForwardOpts::default()
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(opts.threads)
            .build()?;
        let tower_device = TowerDevice::resolve(match kind {
            EngineKind::Npu => TowerDevice::Npu,
            EngineKind::Cpu | EngineKind::Emu => TowerDevice::Cpu,
        })?;
        Ok(Self {
            backbone,
            head,
            lm_head,
            tokenizer,
            opts,
            pool,
            dir: dir.to_path_buf(),
            tower_device,
            vision: Mutex::new(LazySlot::default()),
            images_supported: VisionTower::available(dir),
            audio: Mutex::new(LazySlot::default()),
            audio_supported: AudioTower::available(dir),
            tower_release: tower_release_from_env(),
            engine_kind: kind,
            attn,
        })
    }

    /// Whether this checkpoint directory can serve `images` and `videos` (it holds the vision
    /// tower).
    pub fn images_supported(&self) -> bool {
        self.images_supported
    }

    /// Whether this checkpoint directory can serve `audio` and soundtracks (it holds the audio
    /// tower).
    pub fn audio_supported(&self) -> bool {
        self.audio_supported
    }

    /// Whether any media is served (the union used by the HTTP front's guards).
    pub fn media_supported(&self) -> bool {
        self.images_supported || self.audio_supported
    }

    /// Install the disk-backed prefix K/V cache (`--kv-cache-dir`). This never fails
    /// the load: a locked, corrupt or over-budget namespace is reported and the model
    /// serves uncached. Text records hit/capture; media records never do.
    pub fn install_kv_cache(&mut self, opts: &super::cache::Options) {
        let fp = match thinker_fingerprint(&self.dir) {
            Ok(fp) => fp,
            Err(e) => {
                warn_kv(&format!("could not fingerprint the checkpoint: {e:#}"));
                return;
            }
        };
        let cfg = &self.backbone.cfg;
        let variant = format!(
            "{:?}/{:?}/threads{}/L{}K{}D{}H{}/{}",
            self.engine_kind,
            self.attn,
            self.opts.threads,
            cfg.layers,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.hidden,
            self.backbone
                .engine_label()
                .unwrap_or_else(|| "cpu-f32".to_string()),
        );
        let config = super::cache::Config {
            root: opts.dir.clone(),
            model_fingerprint: fp.clone(),
            variant: variant.clone(),
            geometry: super::cache::Geometry {
                layers: cfg.layers,
                kv_heads: cfg.kv_heads,
                head_dim: cfg.head_dim,
                hidden: cfg.hidden,
            },
            budget_bytes: opts.budget_mb.saturating_mul(1 << 20),
        };
        match super::cache::open(config) {
            Ok(super::cache::Open::Enabled(cache)) => {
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
                self.backbone.set_kv_cache(cache);
            }
            Ok(super::cache::Open::Disabled(why)) => warn_kv(&why),
            Err(e) => warn_kv(&format!("{e:#}")),
        }
    }

    /// Drop both towers after a request when `ROCKET_CLEF_TOWER_RELEASE=1`: this frees their
    /// resident NPU weights (~1.07 GiB vision + ~1.2 GiB audio of BOs) and mmapped shards.
    /// The slots are `None` again, so the next request of each modality reopens/repacks only
    /// the tower it needs. A no-op by default (the towers stay resident for the process).
    pub fn release_towers(&self) {
        if !self.tower_release {
            return;
        }
        let vision = self.vision.lock().unwrap_or_else(|p| p.into_inner()).take();
        let audio = self.audio.lock().unwrap_or_else(|p| p.into_inner()).take();
        if vision.is_some() || audio.is_some() {
            crate::util::mem::trim_heap();
            tracing::info!(
                vision = vision.is_some(),
                audio = audio.is_some(),
                "clef towers released (ROCKET_CLEF_TOWER_RELEASE=1)"
            );
            eprintln!(
                "clef: released tower weights (vision={}, audio={}; the next request reopens them)",
                vision.is_some(),
                audio.is_some()
            );
        }
    }

    /// Drop the towers that have not been used for `timeout` (`--unload-idle`),
    /// returning whether anything was dropped. The next request of a dropped
    /// modality reopens it, exactly like [`ClefModel::release_towers`].
    pub fn unload_idle_towers(&self, timeout: Duration) -> bool {
        let vision = self
            .vision
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take_if_idle(timeout);
        let audio = self
            .audio
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take_if_idle(timeout);
        if vision.is_none() && audio.is_none() {
            return false;
        }
        crate::util::mem::trim_heap();
        tracing::info!(
            vision = vision.is_some(),
            audio = audio.is_some(),
            "clef towers unloaded (idle)"
        );
        eprintln!(
            "clef: unloaded tower weights after idle (vision={}, audio={}; the next request reopens them)",
            vision.is_some(),
            audio.is_some()
        );
        true
    }

    /// The audio tower, opened on first use (shards indexed, and on the NPU every linear
    /// packed as a resident fp16 weight: ~1.2 GiB of BOs).
    fn audio_tower(&self) -> Result<Arc<AudioTower>> {
        let mut slot = self.audio.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(t) = slot.get() {
            return Ok(t);
        }
        anyhow::ensure!(
            self.audio_supported,
            "{} holds no audio tower (a clef-pack skips `thinker.audio_tower.*`): serve the BF16 \
             checkpoint or the AutoRound shards to answer audio requests",
            self.dir.display()
        );
        let t0 = std::time::Instant::now();
        let tower = AudioTower::open(&self.dir, self.tower_device, tower_threads())
            .context("open the audio tower")?;
        let seconds = t0.elapsed().as_secs_f64();
        eprintln!(
            "clef: audio tower opened in {seconds:.1}s ({})",
            tower.label()
        );
        tracing::info!(
            modality = "audio",
            seconds,
            placement = %tower.label(),
            "clef tower loaded (lazy, first use)"
        );
        let tower = Arc::new(tower);
        slot.install(tower.clone());
        Ok(tower)
    }

    /// The vision tower, opened on first use (shards indexed, and on the NPU every linear
    /// packed as a resident fp16 weight: ~1 GiB of BOs).
    fn vision_tower(&self) -> Result<Arc<VisionTower>> {
        let mut slot = self.vision.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(t) = slot.get() {
            return Ok(t);
        }
        anyhow::ensure!(
            self.images_supported,
            "{} holds no vision tower (a clef-pack skips `thinker.visual.*`): serve the BF16 \
             checkpoint or the AutoRound shards to answer image requests",
            self.dir.display()
        );
        let t0 = std::time::Instant::now();
        let tower = VisionTower::open(&self.dir, self.tower_device, tower_threads())
            .context("open the vision tower")?;
        let seconds = t0.elapsed().as_secs_f64();
        eprintln!(
            "clef: vision tower opened in {seconds:.1}s ({})",
            tower.label()
        );
        tracing::info!(
            modality = "vision",
            seconds,
            placement = %tower.label(),
            "clef tower loaded (lazy, first use)"
        );
        let tower = Arc::new(tower);
        slot.install(tower.clone());
        Ok(tower)
    }

    /// Run the vision tower over a record's images and line the rows up with its placeholders
    /// (`None` for a text-only record). A device failure unwinds as the typed panic the server
    /// maps; anything else fails this record alone.
    fn media_features(&self, enc: &EncodedRecord) -> Result<Option<MediaFeatures>> {
        let Some(media) = &enc.media else {
            return Ok(None);
        };
        let check =
            std::env::var("ROCKET_CLEF_TOWER_CHECK").is_ok_and(|v| !v.is_empty() && v != "0");
        let mut out = TowerOutputs::default();
        if !media.images.is_empty() || !media.videos.is_empty() {
            let tower = self.vision_tower()?;
            let t0 = std::time::Instant::now();
            out = self
                .pool
                .install(|| tower.encode_media(&media.images, &media.videos, self.opts.threads))
                .inspect_err(engine::raise_if_device_failure)
                .context("vision tower")?;
            let patches: usize = media.images.iter().map(|i| i.patches()).sum::<usize>()
                + media.videos.iter().map(|v| v.patches()).sum::<usize>();
            eprintln!(
                "clef: vision tower: {} image(s), {} video(s), {patches} patches -> {} tokens in {:.1}s",
                media.images.len(),
                media.videos.len(),
                patches / 4,
                t0.elapsed().as_secs_f64()
            );
            if tower.device() != TowerDevice::Cpu && check {
                for (i, img) in media.images.iter().enumerate() {
                    match self
                        .pool
                        .install(|| tower.check_against_cpu(img, self.opts.threads))
                    {
                        Ok(report) => {
                            eprintln!("clef: tower check images[{i}] vs f32 CPU: {report}")
                        }
                        Err(e) => eprintln!("clef: tower check images[{i}] failed: {e:#}"),
                    }
                }
                for (i, v) in media.videos.iter().enumerate() {
                    match self
                        .pool
                        .install(|| tower.check_pixels(&v.pixels, v.grid, self.opts.threads))
                    {
                        Ok(report) => {
                            eprintln!("clef: tower check videos[{i}] vs f32 CPU: {report}")
                        }
                        Err(e) => eprintln!("clef: tower check videos[{i}] failed: {e:#}"),
                    }
                }
            }
            tower.trim(crate::util::mem::keep_scratch_mib() * 1024 * 1024);
            // The idle window starts when the tower's work ended, not when it
            // was opened: a 30 s tower forward must not look idle already.
            self.vision
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .touch();
        }
        if let Some(mel) = &media.audio {
            let tower = self.audio_tower()?;
            let t0 = std::time::Instant::now();
            let a = self
                .pool
                .install(|| tower.forward(mel, self.opts.threads, &[]))
                .inspect_err(engine::raise_if_device_failure)
                .context("audio tower")?;
            eprintln!(
                "clef: audio tower: {} clip(s), {} mel frames -> {} tokens in {:.1}s",
                mel.clips(),
                mel.valid.iter().sum::<usize>(),
                a.features.len() / self.backbone.cfg.hidden,
                t0.elapsed().as_secs_f64()
            );
            out.audio = a.features;
            if tower.device() != TowerDevice::Cpu && check {
                match self
                    .pool
                    .install(|| tower.check_against_cpu(mel, self.opts.threads))
                {
                    Ok(report) => eprintln!("clef: tower check audio vs f32 CPU: {report}"),
                    Err(e) => eprintln!("clef: tower check audio failed: {e:#}"),
                }
            }
            tower.trim(crate::util::mem::keep_scratch_mib() * 1024 * 1024);
            self.audio.lock().unwrap_or_else(|p| p.into_inner()).touch();
        }
        let positions = rope_index(&enc.input_ids, &media.layout)?;
        MediaFeatures::assemble(
            &enc.input_ids,
            Some(positions),
            &out,
            self.backbone.cfg.hidden,
        )
        .map(Some)
    }

    /// Answer one request. `max_length` caps the whole record in tokens (the release's
    /// default is [`DEFAULT_MAX_LENGTH`]); images count toward it, audio/video are refused. A
    /// client error is an [`Invalid`](super::request::Invalid) in the error chain.
    pub fn answer(&self, req: &ClefRequest, max_length: usize) -> Result<Answered> {
        let result = self.answer_inner(req, max_length);
        self.release_towers();
        result
    }

    fn answer_inner(&self, req: &ClefRequest, max_length: usize) -> Result<Answered> {
        let encoded = encode_request(&self.tokenizer, req, max_length)?;
        let ids = &encoded.input_ids;
        let features = self.media_features(&encoded)?;
        let out = self.backbone.forward_record(
            RecordRef {
                ids,
                media: features.as_ref(),
                state_end: encoded.state_end,
            },
            &self.opts,
        )?;
        let spans: Vec<_> = encoded.questions.iter().map(|q| q.spans()).collect();
        let logits = self.pool.install(|| {
            self.head
                .forward(&out.final_normed, ids, &spans, &self.lm_head)
        });
        // The head read lm_head rows through its own mapping of the shard and the joint
        // head widened its matrices from another; give both page sets back before
        // answering (the answer was computed, so even a head error leaves nothing to
        // read again).
        self.lm_head.release();
        self.head.release();
        let logits = logits?;
        assemble(req, &encoded, &logits)
    }

    /// The tokenizer (a clone is how the server encodes a request before queueing it).
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Validate and encode one request (the client-error half of [`ClefModel::answer`]).
    pub fn encode(&self, req: &ClefRequest, max_length: usize) -> Result<EncodedRecord> {
        encode_request(&self.tokenizer, req, max_length)
    }

    /// Answer several requests with their thinker passes shared (see
    /// [`Backbone::forward_batch`]): results come back in input order, a request that
    /// fails validation/encoding (or the head) fails alone, a failure of a shared pass
    /// fails that pass's members. Each answer is bit-identical to [`ClefModel::answer`]
    /// on the request alone (engine permitting, see the batching notes).
    /// `max_batch_tokens` caps the rows of one shared pass (`0` = no cap).
    pub fn answer_batch(
        &self,
        reqs: &[&ClefRequest],
        max_length: usize,
        max_batch_tokens: usize,
    ) -> BatchAnswers {
        let encoded: Vec<Result<EncodedRecord>> =
            reqs.iter().map(|r| self.encode(r, max_length)).collect();
        self.answer_encoded(reqs, encoded, max_batch_tokens)
    }

    /// [`ClefModel::answer_batch`] for records the caller already validated and
    /// encoded (the server does that before queueing); an `Err` entry fails that
    /// request alone and keeps its error (so an `Invalid` stays a client error).
    pub fn answer_encoded(
        &self,
        reqs: &[&ClefRequest],
        encoded: Vec<Result<EncodedRecord>>,
        max_batch_tokens: usize,
    ) -> BatchAnswers {
        let result = self.answer_encoded_inner(reqs, encoded, max_batch_tokens);
        self.release_towers();
        result
    }

    fn answer_encoded_inner(
        &self,
        reqs: &[&ClefRequest],
        encoded: Vec<Result<EncodedRecord>>,
        max_batch_tokens: usize,
    ) -> BatchAnswers {
        assert_eq!(reqs.len(), encoded.len());
        let mut results: Vec<Option<Result<Answered>>> = (0..reqs.len()).map(|_| None).collect();
        let (mut idx, mut recs) = (Vec::new(), Vec::new());
        for (i, e) in encoded.into_iter().enumerate() {
            match e {
                Ok(r) => {
                    idx.push(i);
                    recs.push(r);
                }
                Err(e) => results[i] = Some(Err(e)),
            }
        }
        // Tower runs first (one record's failure fails that record alone); records whose
        // tower failed leave the shared thinker pass.
        let mut features: Vec<Option<MediaFeatures>> = Vec::with_capacity(recs.len());
        let (mut idx2, mut recs2) = (Vec::new(), Vec::new());
        for (&i, mut r) in idx.iter().zip(recs) {
            match self.media_features(&r) {
                Ok(f) => {
                    features.push(f);
                    idx2.push(i);
                    // The tower run consumed the decoded/preprocessed media; the
                    // thinker only needs the token ids and the features.
                    r.media = None;
                    recs2.push(r);
                }
                Err(e) => results[i] = Some(Err(e)),
            }
        }
        let (idx, recs) = (idx2, recs2);
        let refs: Vec<RecordRef<'_>> = recs
            .iter()
            .zip(&features)
            .map(|(r, f)| RecordRef {
                ids: &r.input_ids,
                media: f.as_ref(),
                state_end: r.state_end,
            })
            .collect();
        let mut chunks = Vec::new();
        match self
            .backbone
            .forward_batch_media(&refs, &self.opts, max_batch_tokens)
        {
            Err(e) => {
                let msg = format!("{e:#}");
                for &i in &idx {
                    results[i] = Some(Err(anyhow::anyhow!("{msg}")));
                }
            }
            Ok(fwd) => {
                chunks = fwd.chunks;
                for ((&i, enc), out) in idx.iter().zip(&recs).zip(fwd.outs) {
                    results[i] = Some(out.and_then(|out| {
                        let spans: Vec<_> = enc.questions.iter().map(|q| q.spans()).collect();
                        let logits = self.pool.install(|| {
                            self.head.forward(
                                &out.final_normed,
                                &enc.input_ids,
                                &spans,
                                &self.lm_head,
                            )
                        })?;
                        assemble(reqs[i], enc, &logits)
                    }));
                }
            }
        }
        // The head ran per record through lm_head's own shard mapping and widened its
        // matrices from the joint-head mapping; release both page sets once for the
        // whole batch (a record whose head failed read nothing more).
        self.lm_head.release();
        self.head.release();
        // The head ran after the per-layer samples: fold its resident pages in, so the
        // reported peaks cover the whole request (the head's mmapped weights are the
        // file-backed part).
        self.backbone.observe_memory();
        BatchAnswers {
            results: results
                .into_iter()
                .map(|r| r.expect("every request has a result"))
                .collect(),
            chunks,
        }
    }
}

/// The results of [`ClefModel::answer_batch`], in request order, and the shared passes.
pub struct BatchAnswers {
    pub results: Vec<Result<Answered>>,
    pub chunks: Vec<super::model::BatchChunk>,
}

impl BatchAnswers {
    /// Expert records read over all passes (0 on the plain CPU path, which has no phases).
    pub fn experts_read(&self) -> usize {
        self.chunks
            .iter()
            .filter_map(|c| c.phases.as_ref())
            .map(|p| p.experts)
            .sum()
    }

    /// Prefix rows served from the K/V cache over all passes.
    pub fn cached_rows(&self) -> usize {
        self.chunks.iter().map(|c| c.cached_rows).sum()
    }

    /// Rows actually committed to the cache over all cold passes (0 when a capture
    /// was declined by the budget or failed).
    pub fn captured_rows(&self) -> usize {
        self.chunks.iter().map(|c| c.captured_rows).sum()
    }
}

/// The NPU engine of an aarch64 `npu` build, or the host emulation when `emu`.
///
/// `shared` is an already-opened AutoRound store (the backbone's); `None` opens one
/// from `dir` (the pack path and the emulated/one-off callers).
fn build_engine(
    dir: &Path,
    cfg: &super::model::TextConfig,
    threads: usize,
    emu: bool,
    shared: Option<Arc<dyn ClefStore>>,
) -> Result<Box<dyn LayerEngine>> {
    let pack: Arc<dyn ClefStore> = match shared {
        Some(store) => store,
        None => {
            if PackDir::is_pack(dir) {
                Arc::new(PackDir::open(dir)?)
            } else {
                Arc::new(ShardStore::open(dir)?)
            }
        }
    };
    let attn = engine::attn_device_from_env()?;
    if emu {
        return Ok(Box::new(engine::emu_engine(
            pack,
            cfg.clone(),
            threads,
            attn,
        )));
    }
    #[cfg(all(feature = "npu", target_arch = "aarch64"))]
    {
        Ok(Box::new(super::engine_npu::npu_engine(
            pack,
            cfg.clone(),
            threads,
            attn,
        )?))
    }
    #[cfg(not(all(feature = "npu", target_arch = "aarch64")))]
    {
        let _ = (pack, attn);
        anyhow::bail!("this build has no NPU support (aarch64 + the `npu` feature)")
    }
}

/// The `clef: plan seam ...` line of the R2b/R5 seam. Only an engine whose dense
/// backend serves the block plan's weight slots registers one (the NPU engine;
/// `CpuDense`/`EmuDense` keep the legacy per-op path), and `--plan off` (or the
/// environment) skips the attempt altogether. `built` is the number of layers
/// that got a plan (a layer whose small tensors are missing keeps the legacy
/// path and logs its own line).
fn clef_seam_line(plan: PlanSwitch, layers: usize, slots: bool, built: usize, kind: EngineKind) {
    if !plan.on {
        eprintln!(
            "clef: plan seam off ({}), the legacy layer path runs on all {layers} layers",
            plan.reason()
        );
        return;
    }
    if !slots {
        let engine = match kind {
            EngineKind::Cpu => "CPU",
            EngineKind::Emu => "emulated",
            EngineKind::Npu => "NPU",
        };
        eprintln!(
            "clef: plan seam skipped (the {engine} engine has no plan slots; {}), the legacy \
             layer path runs on all {layers} layers",
            plan.reason()
        );
        return;
    }
    eprintln!(
        "clef: plan seam on {built}/{layers} layers ({})",
        plan.reason()
    );
}

/// softmax per question -> `systemone_answer` -> `{"model", "answers", "usage"}`
/// (answers keyed by question id in request order).
pub fn assemble(
    req: &ClefRequest,
    encoded: &EncodedRecord,
    logits: &[Vec<f32>],
) -> Result<Answered> {
    let mut answers = Map::new();
    let mut all = Vec::new();
    for (q, l) in encoded.questions.iter().zip(logits) {
        let probs = probabilities(&q.option_ids, l);
        let question = req
            .questions
            .get(&q.id)
            .with_context(|| format!("no question `{}` in the request", q.id))?;
        answers.insert(q.id.clone(), systemone_answer(question, &probs)?);
        all.push((q.id.clone(), probs));
    }
    let tokens = encoded.input_ids.len();
    Ok(Answered {
        response: json!({
            "model": req.model,
            "answers": answers,
            "usage": {"input_tokens": tokens, "output_tokens": 0},
        }),
        tokens,
        questions: encoded.questions.len(),
        probabilities: all,
    })
}

#[cfg(test)]
mod tests;
