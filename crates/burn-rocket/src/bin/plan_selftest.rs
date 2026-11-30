//! Device gate for the plan seam (`rocket_plan_register` / `rocket_plan_run` and
//! the EmbeddingGemma 2 `rocket_gemma_plan_register` / `rocket_gemma_plan_run`).
//!
//! A synthetic block runs twice on the NPU: once through the plan (one extension
//! call) and once through the equivalent series of individual ops — the same
//! composition the model's layer uses. The two outputs must be bit-identical,
//! which is the property the plan path ships on.
//!
//! qwen3 mode (default): `rms_norm -> q|k|v -> qk-norm -> rope -> causal
//! attention -> o -> residual -> rms_norm -> gate|up -> silu*up -> down ->
//! residual`, default geometry the qwen3 embedding block (hidden 1024, 16/8
//! heads of 128, inter 3072). Usage:
//!
//! `plan_selftest [chunk] [s] [hidden] [n_head] [n_kv] [head_dim] [inter]`
//!
//! Gemma mode (`plan_selftest gemma [s] [chunk] [sliding 0|1]`) runs the
//! EmbeddingGemma 2 text block (`TextLayer::forward`): bidirectional attention
//! with qk-norms and a sliding band or no mask, the GELU-gated MLP and the PLE
//! residual sub-block, then `x * layer_scalar`, at the checkpoint geometry
//! (hidden 512, 4/2 heads of 256, inter 2048, PLE 512, window 512). `s` below
//! the chunk width takes the whole-sequence attention call, above it the
//! per-chunk `attention_window_block` schedule with a ragged tail; each run also
//! covers the other schedule.

use burn::prelude::*;
use burn::tensor::Distribution;
use burn::tensor::s;
use burn_rocket::{WeightId, attention_causal_block_window, attention_causal_window};

struct Geom {
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    inter: usize,
}

struct Weights {
    qkv: WeightId,
    o: WeightId,
    gate_up: WeightId,
    down: WeightId,
    input_norm: Tensor<1>,
    post_norm: Tensor<1>,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    plan: u64,
}

fn rand2(n: usize, k: usize, device: &Device) -> Tensor<2> {
    // Small uniform-ish values: fp16 attention scores must stay far from the
    // ±65504 saturation surface.
    Tensor::<2>::random([n, k], Distribution::Uniform(-0.1, 0.1), device)
}

fn rand1(n: usize, device: &Device) -> Tensor<1> {
    Tensor::<1>::random([n], Distribution::Uniform(0.5, 1.5), device)
}

fn build(device: &Device, g: &Geom, chunk: usize) -> Weights {
    let qw = g.n_head * g.head_dim;
    let kw = g.n_kv * g.head_dim;
    let wq = rand2(qw, g.hidden, device);
    let wk = rand2(kw, g.hidden, device);
    let wv = rand2(kw, g.hidden, device);
    let wo = rand2(g.hidden, qw, device);
    let wg = rand2(g.inter, g.hidden, device);
    let wu = rand2(g.inter, g.hidden, device);
    let wd = rand2(g.hidden, g.inter, device);
    let qkv = burn_rocket::pack3(wq, wk, wv);
    let o = burn_rocket::pack(wo);
    let gate_up = burn_rocket::pack2(wg, wu);
    let down = burn_rocket::pack(wd);
    let input_norm = rand1(g.hidden, device);
    let post_norm = rand1(g.hidden, device);
    let q_norm = rand1(g.head_dim, device);
    let k_norm = rand1(g.head_dim, device);
    let plan = burn_rocket::plan_register(
        input_norm.clone(),
        post_norm.clone(),
        q_norm.clone(),
        k_norm.clone(),
        qkv,
        o,
        gate_up,
        down,
        g.hidden,
        g.n_head,
        g.n_kv,
        g.head_dim,
        g.inter,
        chunk,
        1e-6,
    );
    Weights {
        qkv,
        o,
        gate_up,
        down,
        input_norm,
        post_norm,
        q_norm,
        k_norm,
        plan,
    }
}

/// The per-op composition of one block, written the way `qwen3_embedding`'s
/// layer writes it (the reference the plan must reproduce).
fn block_reference(
    x: Tensor<3>,
    cos: Tensor<2>,
    sin: Tensor<2>,
    w: &Weights,
    g: &Geom,
    chunk: usize,
    qkv: &WeightId,
) -> Tensor<3> {
    let [_, s, _] = x.dims();
    let qw = g.n_head * g.head_dim;
    let kw = g.n_kv * g.head_dim;
    let scale = 1.0 / (g.head_dim as f64).sqrt();

    let h = burn_rocket::rms_norm(x.clone(), w.input_norm.clone(), 1e-6);
    let qkv = burn_rocket::matmul(h, qkv);
    let q = qkv
        .clone()
        .slice(s![.., .., 0..qw])
        .reshape([1, s, g.n_head, g.head_dim]);
    let k = qkv
        .clone()
        .slice(s![.., .., qw..qw + kw])
        .reshape([1, s, g.n_kv, g.head_dim]);
    let v = qkv
        .slice(s![.., .., qw + kw..qw + 2 * kw])
        .reshape([1, s, g.n_kv, g.head_dim]);
    let q = burn_rocket::rms_norm(q, w.q_norm.clone(), 1e-6);
    let k = burn_rocket::rms_norm(k, w.k_norm.clone(), 1e-6);
    let q = burn_rocket::rope_apply(q, cos.clone(), sin.clone());
    let k = burn_rocket::rope_apply(k, cos, sin);

    let qf = q.reshape([1, s, qw]);
    let kf = k.reshape([1, s, kw]);
    let vf = v.reshape([1, s, kw]);
    let o = if chunk == 0 || s <= chunk {
        attention_causal_window(qf, kf, vf, g.n_head, g.n_kv, g.head_dim, scale, None, -1)
    } else {
        let mut outs: Vec<Tensor<3>> = Vec::new();
        let mut q0 = 0;
        while q0 < s {
            let q1 = (q0 + chunk).min(s);
            let qc = qf.clone().slice(s![.., q0..q1, ..]);
            let kc = kf.clone().slice(s![.., 0..q1, ..]);
            let vc = vf.clone().slice(s![.., 0..q1, ..]);
            outs.push(attention_causal_block_window(
                qc, kc, vc, g.n_head, g.n_kv, g.head_dim, scale, None, -1, q0 as i64, 0,
            ));
            q0 = q1;
        }
        if outs.len() == 1 {
            outs.pop().unwrap()
        } else {
            Tensor::cat(outs, 1)
        }
    };

    let o = burn_rocket::matmul(o, &w.o);
    let x = o + x;

    let h = burn_rocket::rms_norm(x.clone(), w.post_norm.clone(), 1e-6);
    let gu = burn_rocket::matmul(h, &w.gate_up);
    let gate = gu.clone().slice(s![.., .., 0..g.inter]);
    let up = gu.slice(s![.., .., g.inter..2 * g.inter]);
    let act = burn_rocket::silu_mul(gate, up);
    burn_rocket::matmul(act, &w.down) + x
}

fn vec(t: Tensor<3>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

fn case(device: &Device, g: &Geom, s: usize, chunk: usize) -> bool {
    let w = build(device, g, chunk);
    let x = Tensor::<3>::random([1, s, g.hidden], Distribution::Uniform(-1.0, 1.0), device);
    let cos = Tensor::<2>::random(
        [s, g.head_dim / 2],
        Distribution::Uniform(-1.0, 1.0),
        device,
    );
    let sin = Tensor::<2>::random(
        [s, g.head_dim / 2],
        Distribution::Uniform(-1.0, 1.0),
        device,
    );

    let want = vec(block_reference(
        x.clone(),
        cos.clone(),
        sin.clone(),
        &w,
        g,
        chunk,
        &w.qkv,
    ));
    let got = vec(burn_rocket::plan_run(x, cos, sin, w.plan));

    let differing = want.iter().zip(&got).filter(|(a, b)| a != b).count();
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "plan_selftest: hidden={} heads={}/{} d={} inter={} s={s} chunk={chunk} \
         values={} differing={differing} peak={peak:.4e}",
        g.hidden,
        g.n_head,
        g.n_kv,
        g.head_dim,
        g.inter,
        want.len()
    );
    if differing > 0 {
        let first = want.iter().zip(&got).position(|(a, b)| a != b).unwrap();
        eprintln!(
            "  first difference at {first}: ref={} plan={}",
            want[first], got[first]
        );
    }
    differing == 0
}

// ---------------------------------------------------------------------------
// EmbeddingGemma 2 text block
// ---------------------------------------------------------------------------

struct GemmaGeom {
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    inter: usize,
    ple: usize,
    /// The checkpoint's symmetric sliding band (`sliding_window`).
    window: usize,
}

struct GemmaWeights {
    q: WeightId,
    k: WeightId,
    v: WeightId,
    o: WeightId,
    gate: WeightId,
    up: WeightId,
    down: WeightId,
    ple_gate: WeightId,
    ple_proj: WeightId,
    input_norm: Tensor<1>,
    post_attn_norm: Tensor<1>,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    pre_ffn_norm: Tensor<1>,
    post_ffn_norm: Tensor<1>,
    post_ple_norm: Tensor<1>,
    layer_scalar: Tensor<1>,
    plan: u64,
}

fn build_gemma(device: &Device, g: &GemmaGeom, sliding: bool) -> GemmaWeights {
    let qw = g.n_head * g.head_dim;
    let kw = g.n_kv * g.head_dim;
    let q = burn_rocket::pack(rand2(qw, g.hidden, device));
    let k = burn_rocket::pack(rand2(kw, g.hidden, device));
    let v = burn_rocket::pack(rand2(kw, g.hidden, device));
    let o = burn_rocket::pack(rand2(g.hidden, qw, device));
    let gate = burn_rocket::pack(rand2(g.inter, g.hidden, device));
    let up = burn_rocket::pack(rand2(g.inter, g.hidden, device));
    let down = burn_rocket::pack(rand2(g.hidden, g.inter, device));
    let ple_gate = burn_rocket::pack(rand2(g.ple, g.hidden, device));
    let ple_proj = burn_rocket::pack(rand2(g.hidden, g.ple, device));

    let input_norm = rand1(g.hidden, device);
    let post_attn_norm = rand1(g.hidden, device);
    let q_norm = rand1(g.head_dim, device);
    let k_norm = rand1(g.head_dim, device);
    let pre_ffn_norm = rand1(g.hidden, device);
    let post_ffn_norm = rand1(g.hidden, device);
    let post_ple_norm = rand1(g.hidden, device);
    let layer_scalar = rand1(1, device);

    let ids: Vec<f32> = [q, k, v, o, gate, up, down, ple_gate, ple_proj]
        .iter()
        .map(|w| w.id() as f32)
        .collect();
    let mut params: Vec<f32> = Vec::with_capacity(5 * g.hidden + 2 * g.head_dim + 1);
    for gamma in [
        input_norm.clone(),
        post_attn_norm.clone(),
        q_norm.clone(),
        k_norm.clone(),
        pre_ffn_norm.clone(),
        post_ffn_norm.clone(),
        post_ple_norm.clone(),
        layer_scalar.clone(),
    ] {
        params.extend(gamma.into_data().try_to_vec::<f32>().unwrap());
    }
    let plan = burn_rocket::gemma_plan_register(
        Tensor::<1>::from_data(TensorData::new(ids, [9]), device),
        Tensor::<1>::from_data(
            TensorData::new(params, [5 * g.hidden + 2 * g.head_dim + 1]),
            device,
        ),
        g.hidden,
        g.n_head,
        g.n_kv,
        g.head_dim,
        g.inter,
        g.ple,
        g.window,
        sliding,
        1e-6,
    );
    GemmaWeights {
        q,
        k,
        v,
        o,
        gate,
        up,
        down,
        ple_gate,
        ple_proj,
        input_norm,
        post_attn_norm,
        q_norm,
        k_norm,
        pre_ffn_norm,
        post_ffn_norm,
        post_ple_norm,
        layer_scalar,
        plan,
    }
}

/// The per-op composition of one EmbeddingGemma 2 text block, written the way
/// `TextLayer::forward` writes it (the reference the plan must reproduce):
/// bidirectional attention with qk-norms, the GELU MLP and the PLE residual.
#[allow(clippy::too_many_arguments)]
fn gemma_reference(
    x: Tensor<3>,
    ple_i: Tensor<3>,
    cos: Tensor<2>,
    sin: Tensor<2>,
    w: &GemmaWeights,
    g: &GemmaGeom,
    chunk: usize,
    sliding: bool,
) -> Tensor<3> {
    let [_, s, _] = x.dims();
    let qw = g.n_head * g.head_dim;
    let kw = g.n_kv * g.head_dim;

    let h = burn_rocket::rms_norm(x.clone(), w.input_norm.clone(), 1e-6);
    let q = burn_rocket::matmul(h.clone(), &w.q).reshape([1, s, g.n_head, g.head_dim]);
    let k = burn_rocket::matmul(h.clone(), &w.k).reshape([1, s, g.n_kv, g.head_dim]);
    let v = burn_rocket::matmul(h, &w.v).reshape([1, s, g.n_kv, g.head_dim]);
    let q = burn_rocket::rms_norm(q, w.q_norm.clone(), 1e-6);
    let k = burn_rocket::rms_norm(k, w.k_norm.clone(), 1e-6);
    let v = burn_rocket::rms_norm_noscale(v, 1e-6);
    let q = burn_rocket::rope_apply(q, cos.clone(), sin.clone());
    let k = burn_rocket::rope_apply(k, cos, sin);

    let qf = q.reshape([1, s, qw]);
    let kf = k.reshape([1, s, kw]);
    let vf = v.reshape([1, s, kw]);
    let o = if s > chunk {
        let chunk = chunk.max(1);
        let mut outs: Vec<Tensor<3>> = Vec::new();
        let mut q0 = 0;
        while q0 < s {
            let q1 = (q0 + chunk).min(s);
            let (k0, k1, window) = if sliding {
                (
                    q0.saturating_sub(g.window),
                    (q1 + g.window).min(s),
                    g.window as i64,
                )
            } else {
                (0, s, -1)
            };
            let qc = qf.clone().slice(s![.., q0..q1, ..]);
            let kc = kf.clone().slice(s![.., k0..k1, ..]);
            let vc = vf.clone().slice(s![.., k0..k1, ..]);
            outs.push(burn_rocket::attention_window_block(
                qc, kc, vc, g.n_head, g.n_kv, g.head_dim, 1.0, None, window, q0 as i64, k0 as i64,
            ));
            q0 = q1;
        }
        if outs.len() == 1 {
            outs.pop().unwrap()
        } else {
            Tensor::cat(outs, 1)
        }
    } else {
        let window = if sliding { g.window as i64 } else { -1 };
        burn_rocket::attention_window(qf, kf, vf, g.n_head, g.n_kv, g.head_dim, 1.0, None, window)
    };
    let o = burn_rocket::matmul(o, &w.o);
    let post = burn_rocket::rms_norm(o, w.post_attn_norm.clone(), 1e-6);
    let x = x + post;

    let h = burn_rocket::rms_norm(x.clone(), w.pre_ffn_norm.clone(), 1e-6);
    let gate = burn_rocket::matmul(h.clone(), &w.gate);
    let up = burn_rocket::matmul(h, &w.up);
    let d = burn_rocket::matmul(burn_rocket::gelu_mul(gate, up), &w.down);
    let d = burn_rocket::rms_norm(d, w.post_ffn_norm.clone(), 1e-6);
    let x = x + d;

    let g = burn_rocket::matmul(x.clone(), &w.ple_gate);
    let h = burn_rocket::gelu_mul(g, ple_i);
    let p = burn_rocket::matmul(h, &w.ple_proj);
    let p = burn_rocket::rms_norm(p, w.post_ple_norm.clone(), 1e-6);
    let x = x + p;
    x * w.layer_scalar.clone().reshape([1, 1, 1])
}

fn gemma_case(device: &Device, g: &GemmaGeom, s: usize, chunk: usize, sliding: bool) -> bool {
    let w = build_gemma(device, g, sliding);
    let x = Tensor::<3>::random([1, s, g.hidden], Distribution::Uniform(-1.0, 1.0), device);
    let ple_i = Tensor::<3>::random([1, s, g.ple], Distribution::Uniform(-1.0, 1.0), device);
    let cos = Tensor::<2>::random(
        [s, g.head_dim / 2],
        Distribution::Uniform(-1.0, 1.0),
        device,
    );
    let sin = Tensor::<2>::random(
        [s, g.head_dim / 2],
        Distribution::Uniform(-1.0, 1.0),
        device,
    );

    let want = vec(gemma_reference(
        x.clone(),
        ple_i.clone(),
        cos.clone(),
        sin.clone(),
        &w,
        g,
        chunk,
        sliding,
    ));
    let got = vec(burn_rocket::gemma_plan_run(
        x, ple_i, cos, sin, chunk, w.plan,
    ));

    let differing = want.iter().zip(&got).filter(|(a, b)| a != b).count();
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "plan_selftest gemma: hidden={} heads={}/{} d={} inter={} ple={} s={s} \
         chunk={chunk} sliding={sliding} values={} differing={differing} peak={peak:.4e}",
        g.hidden,
        g.n_head,
        g.n_kv,
        g.head_dim,
        g.inter,
        g.ple,
        want.len()
    );
    if differing > 0 {
        let first = want.iter().zip(&got).position(|(a, b)| a != b).unwrap();
        eprintln!(
            "  first difference at {first}: ref={} plan={}",
            want[first], got[first]
        );
    }
    differing == 0
}

fn arg(i: usize, default: usize) -> usize {
    std::env::args()
        .nth(i)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let device = Device::default();
    burn_rocket::init(3).expect("NPU context");
    burn_rocket::stats_reset();

    let gemma = std::env::args().nth(1).as_deref() == Some("gemma");
    let mut ok = true;
    if gemma {
        let s = arg(2, 13);
        let chunk = arg(3, 512);
        let sliding = arg(4, 0) != 0;
        // The EmbeddingGemma 2 text geometry (checkpoint config.json).
        let g = GemmaGeom {
            hidden: 512,
            n_head: 4,
            n_kv: 2,
            head_dim: 256,
            inter: 2048,
            ple: 512,
            window: 512,
        };
        ok &= gemma_case(&device, &g, s, chunk, sliding);
        // One invocation covers both attention schedules: a dense call below the
        // chunk width, per-chunk calls (with a ragged tail) above it.
        if s <= chunk {
            ok &= gemma_case(&device, &g, chunk + 33, chunk, sliding);
        } else if chunk > 0 {
            ok &= gemma_case(&device, &g, chunk.min(s), chunk, sliding);
        }
    } else {
        let chunk = arg(1, 1024);
        let s = arg(2, 13);
        let g = Geom {
            hidden: arg(3, 1024),
            n_head: arg(4, 16),
            n_kv: arg(5, 8),
            head_dim: arg(6, 128),
            inter: arg(7, 3072),
        };
        ok &= case(&device, &g, s.min(chunk), chunk);
        if s > chunk {
            ok &= case(&device, &g, s, chunk);
        } else {
            // Always cover the chunked schedule with a ragged tail.
            ok &= case(&device, &g, chunk + 33, chunk);
        }
    }

    let st = burn_rocket::stats();
    eprintln!(
        "plan_selftest: plan_calls={} plan_values={} gemma_plan_calls={} \
         gemma_plan_values={} npu_calls={} convert={:.3}s npu={:.3}s",
        st.plan_calls,
        st.plan_values,
        st.gemma_plan_calls,
        st.gemma_plan_values,
        st.calls,
        st.convert_s,
        st.npu_s
    );
    if ok {
        println!("RESULT: PASS");
    } else {
        println!("RESULT: FAIL");
        std::process::exit(1);
    }
}
