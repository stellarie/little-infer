//! Native `little-vk` training driver with checkpointed looped MLP, `DeviceSlimOptim`,
//! t2 STE QAT, and bit-exact `repack_t2_vk_to_gemm` export to `little_gemm`.

use std::path::Path;
use std::time::Instant;

use little_vk::host::VkCtx;
use little_vk::optim::{DeviceSlimOptim, ParamSpec};
use little_vk::pack::{f16_to_f32, pack_t2, quant_t2, repack_t2_vk_to_gemm, T2_BLOCK};
use little_vk::shaders::ShaderLib;
use little_vk::trainstep::run_looped_mlp;

use crate::gemm::LinearWeight;
use crate::log::{log_event, peak_rss_bytes};

pub struct TrainConfig {
    pub m: u32,
    pub h: u32,
    pub f: u32,
    pub n_loops: usize,
    pub steps: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub clip: f64,
    pub qat_t2: bool,
    pub checkpoint: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            m: 32,
            h: 128,
            f: 256,
            n_loops: 2,
            steps: 5,
            lr: 1e-3,
            weight_decay: 0.01,
            clip: 1.0,
            qat_t2: true,
            checkpoint: true,
        }
    }
}

pub struct TrainResult {
    pub initial_loss: f64,
    pub final_loss: f64,
    pub peak_vram_bytes: u64,
    pub w1_t2: LinearWeight,
    pub w2_t2: LinearWeight,
}

/// Straight-through estimator (STE) ternary dequantization for QAT forward.
pub fn ste_dequant_t2(w: &[f32], n: usize, k: usize) -> Vec<f32> {
    let (codes, sc, kp) = quant_t2(w, n, k);
    let nb = kp / T2_BLOCK;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        for c in 0..k {
            let blk = c / T2_BLOCK;
            let s = f16_to_f32(sc[r * nb + blk]);
            let t = codes[r * kp + c] as f32 - 1.0;
            out[r * k + c] = t * s;
        }
    }
    out
}

/// Export latent fp32 weights to `little_gemm` `LinearWeight::T2` via `little-vk`'s
/// `quant_t2` -> `pack_t2` -> `repack_t2_vk_to_gemm` pipeline.
pub fn export_t2_vk_to_gemm(w: &[f32], n: usize, k: usize) -> LinearWeight {
    let (codes, ws, kp) = quant_t2(w, n, k);
    let vk_words = pack_t2(&codes, n, kp);
    let wp = repack_t2_vk_to_gemm(&vk_words, n, kp);
    LinearWeight::T2 { n, k, wp, ws }
}

/// Run native Vulkan training steps on a looped SwiGLU MLP with `DeviceSlimOptim`
/// and optional t2 STE QAT, returning exported `little_gemm` `LinearWeight::T2` weights.
pub fn run_vk_train(vk_root: &Path, cfg: &TrainConfig) -> Result<TrainResult, String> {
    let t0 = Instant::now();
    let ctx = VkCtx::new(0, 0, true)?;
    let mut shaders = ShaderLib::load(&ctx, vk_root)?;

    let m = cfg.m as usize;
    let h = cfg.h as usize;
    let f = cfg.f as usize;

    // Deterministic synthetic batch (x0 -> target)
    let x0: Vec<f32> = (0..m * h).map(|i| ((i as f32 * 0.137).sin()) * 0.5).collect();
    let target: Vec<f32> = (0..m * h).map(|i| ((i as f32 * 0.293).cos()) * 0.5).collect();

    let mut w1: Vec<f32> = (0..2 * f * h).map(|i| ((i as f32 * 0.071).sin()) * 0.05).collect();
    let mut w2: Vec<f32> = (0..h * f).map(|i| ((i as f32 * 0.097).cos()) * 0.05).collect();

    let w1_buf = ctx.alloc_slice(&w1, "train.w1")?;
    let w2_buf = ctx.alloc_slice(&w2, "train.w2")?;
    let dw1_buf = ctx.alloc_zeros((w1.len() * 4) as u64, "train.dw1")?;
    let dw2_buf = ctx.alloc_zeros((w2.len() * 4) as u64, "train.dw2")?;

    let specs = vec![
        ParamSpec { name: "w1".into(), len: w1.len() as u32, decay: true },
        ParamSpec { name: "w2".into(), len: w2.len() as u32, decay: true },
    ];
    let mut optim = DeviceSlimOptim::new(&ctx, specs, cfg.weight_decay, 0.9, 0.99)?;

    let mut initial_loss = 0.0f64;
    let mut final_loss = 0.0f64;
    let mut peak_vram = 0u64;

    for step in 0..cfg.steps {
        let w1_fwd = if cfg.qat_t2 { ste_dequant_t2(&w1, 2 * f, h) } else { w1.clone() };
        let w2_fwd = if cfg.qat_t2 { ste_dequant_t2(&w2, h, f) } else { w2.clone() };

        // Forward + backward with zero dout first? No, we need dout from MSE loss.
        // Run forward pass via run_looped_mlp with unit probe? Even cleaner: compute forward
        // with zero dout to get `out`, or compute MSE gradient in two-stage?
        // Actually `run_looped_mlp` takes `dout` directly, so we do a fast forward pass first
        // only on step 0 or use `out` to compute `dout = 2*(out - target)/(m*h)`.
        let probe = run_looped_mlp(
            &ctx, &mut shaders, &x0, &w1_fwd, &w2_fwd, &vec![0.0f32; m * h],
            cfg.m, cfg.h, cfg.f, cfg.n_loops, cfg.checkpoint,
        )?;
        let inv_n = 2.0f32 / (m * h) as f32;
        let mut loss = 0.0f64;
        let mut dout = vec![0.0f32; m * h];
        for i in 0..m * h {
            let diff = probe.out[i] - target[i];
            loss += (diff as f64) * (diff as f64);
            dout[i] = diff * inv_n;
        }
        loss /= (m * h) as f64;
        if step == 0 {
            initial_loss = loss;
        }
        final_loss = loss;

        let res = run_looped_mlp(
            &ctx, &mut shaders, &x0, &w1_fwd, &w2_fwd, &dout,
            cfg.m, cfg.h, cfg.f, cfg.n_loops, cfg.checkpoint,
        )?;
        peak_vram = peak_vram.max(res.peak_vram_bytes).max(ctx.device_bytes());

        // Upload gradients to device and run DeviceSlimOptim step
        dw1_buf.write_slice(0, &res.dw1)?;
        dw2_buf.write_slice(0, &res.dw2)?;
        let gnorm = optim.step(&mut shaders, &[&w1_buf, &w2_buf], &[&dw1_buf, &dw2_buf], cfg.lr, cfg.clip)?;

        // Sync updated latent weights back for next STE forward
        w1 = w1_buf.read_vec(0, w1.len())?;
        w2 = w2_buf.read_vec(0, w2.len())?;

        log_event(
            "train_step",
            &[
                ("step", format!("{}", step + 1)),
                ("loops", format!("{}", cfg.n_loops)),
                ("qat_t2", format!("{}", cfg.qat_t2)),
                ("loss", format!("{:.6}", loss)),
                ("grad_norm", format!("{:.6}", gnorm)),
                ("peak_vram_bytes", format!("{}", peak_vram)),
            ],
        );
    }

    let w1_t2 = export_t2_vk_to_gemm(&w1, 2 * f, h);
    let w2_t2 = export_t2_vk_to_gemm(&w2, h, f);

    log_event(
        "train_done",
        &[
            ("steps", format!("{}", cfg.steps)),
            ("initial_loss", format!("{:.6}", initial_loss)),
            ("final_loss", format!("{:.6}", final_loss)),
            ("peak_vram_bytes", format!("{}", peak_vram)),
            ("peak_rss_bytes", format!("{}", peak_rss_bytes())),
            ("elapsed_ms", format!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0)),
        ],
    );

    Ok(TrainResult {
        initial_loss,
        final_loss,
        peak_vram_bytes: peak_vram,
        w1_t2,
        w2_t2,
    })
}
