//! Looped Transformer model with RMSNorm, RoPE, MQA/GQA, SwiGLU, circular KV cache,
//! preallocated scratch, and `little_gemm` (f32/q8/t2) linear dispatch.

use crate::gemm::{LinearWeight, WeightFmt};

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_prelude: usize,
    pub n_core: usize,
    pub n_coda: usize,
    pub n_loops: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub loop_norm: bool,
    pub loop_inject: bool,
}

impl Config {
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn n_kv_slots(&self) -> usize {
        self.n_prelude + self.n_core * self.n_loops + self.n_coda
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dim == 0 || self.n_heads == 0 || self.n_kv_heads == 0 || self.head_dim == 0 {
            return Err("zero dimension in Config".into());
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return Err("n_heads must be divisible by n_kv_heads".into());
        }
        if self.head_dim % 2 != 0 {
            return Err("head_dim must be even for RoPE".into());
        }
        if self.n_loops == 0 {
            return Err("n_loops must be >= 1".into());
        }
        if self.max_seq_len == 0 {
            return Err("max_seq_len must be >= 1".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Block {
    pub norm_attn: Vec<f32>,
    pub wq: LinearWeight,
    pub wk: LinearWeight,
    pub wv: LinearWeight,
    pub wo: LinearWeight,
    pub norm_ffn: Vec<f32>,
    pub w_gate: LinearWeight,
    pub w_up: LinearWeight,
    pub w_down: LinearWeight,
}

impl Block {
    pub fn weight_bytes(&self) -> usize {
        (self.norm_attn.len() + self.norm_ffn.len()) * 4
            + self.wq.weight_bytes()
            + self.wk.weight_bytes()
            + self.wv.weight_bytes()
            + self.wo.weight_bytes()
            + self.w_gate.weight_bytes()
            + self.w_up.weight_bytes()
            + self.w_down.weight_bytes()
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    pub cfg: Config,
    pub fmt: WeightFmt,
    pub tok_emb: Vec<f32>,
    pub prelude: Vec<Block>,
    pub core: Vec<Block>,
    pub coda: Vec<Block>,
    pub loop_norm_w: Option<Vec<f32>>,
    pub loop_inject_scale: f32,
    pub final_norm: Vec<f32>,
    pub lm_head: LinearWeight,
}

/// Circular/bounded KV cache supporting sliding-window wraparound when `pos >= cap`.
pub struct KvCache {
    pub cap: usize,
    pub kv_dim: usize,
    pub n_slots: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl KvCache {
    pub fn new(cfg: &Config) -> Self {
        let n_slots = cfg.n_kv_slots();
        let kv_dim = cfg.kv_dim();
        let total = n_slots * cfg.max_seq_len * kv_dim;
        Self {
            cap: cfg.max_seq_len,
            kv_dim,
            n_slots,
            k: vec![0.0f32; total],
            v: vec![0.0f32; total],
        }
    }

    pub fn clear(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
    }

    #[inline]
    fn offset(&self, slot: usize, ring_pos: usize) -> usize {
        (slot * self.cap + ring_pos) * self.kv_dim
    }

    pub fn write(&mut self, slot: usize, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        let ring_pos = pos % self.cap;
        let off = self.offset(slot, ring_pos);
        self.k[off..off + self.kv_dim].copy_from_slice(k_vec);
        self.v[off..off + self.kv_dim].copy_from_slice(v_vec);
    }

    #[inline]
    pub fn k_at(&self, slot: usize, pos: usize) -> &[f32] {
        let off = self.offset(slot, pos % self.cap);
        &self.k[off..off + self.kv_dim]
    }

    #[inline]
    pub fn v_at(&self, slot: usize, pos: usize) -> &[f32] {
        let off = self.offset(slot, pos % self.cap);
        &self.v[off..off + self.kv_dim]
    }
}

/// Preallocated scratch buffers for zero-allocation decode.
pub struct Scratch {
    pub x: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub x_inject: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub scores: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Scratch {
    pub fn new(cfg: &Config) -> Self {
        Self {
            x: vec![0.0; cfg.dim],
            x_norm: vec![0.0; cfg.dim],
            x_inject: vec![0.0; cfg.dim],
            q: vec![0.0; cfg.q_dim()],
            k: vec![0.0; cfg.kv_dim()],
            v: vec![0.0; cfg.kv_dim()],
            attn_out: vec![0.0; cfg.q_dim()],
            proj_out: vec![0.0; cfg.dim],
            gate: vec![0.0; cfg.hidden_dim],
            up: vec![0.0; cfg.hidden_dim],
            scores: vec![0.0; cfg.max_seq_len],
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

#[inline]
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    let inv = (1.0 / ((ss / n as f64) + eps as f64).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
pub fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos - x1 * sin;
            vec[base + i + half] = x0 * sin + x1 * cos;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Deterministic xorshift64* PRNG for reproducible weight initialization.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn uniform(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform(scale)).collect()
    }
}

impl Model {
    pub fn init_random(cfg: Config, fmt: WeightFmt, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let mut rng = Rng::new(seed);
        let scale = 0.08f32;
        let tok_emb = rng.vec(cfg.vocab_size * cfg.dim, scale);

        let mut make_block = || -> Block {
            let norm_attn = vec![1.0f32; cfg.dim];
            let norm_ffn = vec![1.0f32; cfg.dim];
            let wq = LinearWeight::from_f32(&rng.vec(cfg.q_dim() * cfg.dim, scale), cfg.q_dim(), cfg.dim, fmt);
            let wk = LinearWeight::from_f32(&rng.vec(cfg.kv_dim() * cfg.dim, scale), cfg.kv_dim(), cfg.dim, fmt);
            let wv = LinearWeight::from_f32(&rng.vec(cfg.kv_dim() * cfg.dim, scale), cfg.kv_dim(), cfg.dim, fmt);
            let wo = LinearWeight::from_f32(&rng.vec(cfg.dim * cfg.q_dim(), scale), cfg.dim, cfg.q_dim(), fmt);
            let w_gate = LinearWeight::from_f32(&rng.vec(cfg.hidden_dim * cfg.dim, scale), cfg.hidden_dim, cfg.dim, fmt);
            let w_up = LinearWeight::from_f32(&rng.vec(cfg.hidden_dim * cfg.dim, scale), cfg.hidden_dim, cfg.dim, fmt);
            let w_down = LinearWeight::from_f32(&rng.vec(cfg.dim * cfg.hidden_dim, scale), cfg.dim, cfg.hidden_dim, fmt);
            Block { norm_attn, wq, wk, wv, wo, norm_ffn, w_gate, w_up, w_down }
        };

        let prelude = (0..cfg.n_prelude).map(|_| make_block()).collect();
        let core = (0..cfg.n_core).map(|_| make_block()).collect();
        let coda = (0..cfg.n_coda).map(|_| make_block()).collect();
        let loop_norm_w = if cfg.loop_norm { Some(vec![1.0f32; cfg.dim]) } else { None };
        let final_norm = vec![1.0f32; cfg.dim];
        let lm_head = LinearWeight::from_f32(
            &rng.vec(cfg.vocab_size * cfg.dim, scale),
            cfg.vocab_size,
            cfg.dim,
            fmt,
        );

        Ok(Self {
            cfg,
            fmt,
            tok_emb,
            prelude,
            core,
            coda,
            loop_norm_w,
            loop_inject_scale: 0.25,
            final_norm,
            lm_head,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let mut total = (self.tok_emb.len() + self.final_norm.len()) * 4 + self.lm_head.weight_bytes();
        if let Some(ref w) = self.loop_norm_w {
            total += w.len() * 4;
        }
        for b in self.prelude.iter().chain(self.core.iter()).chain(self.coda.iter()) {
            total += b.weight_bytes();
        }
        total
    }

    fn run_block(
        &self,
        blk: &Block,
        slot: usize,
        pos: usize,
        kv: &mut KvCache,
        sc: &mut Scratch,
        threads: i32,
    ) {
        let d = self.cfg.dim;
        let hd = self.cfg.head_dim;
        let n_heads = self.cfg.n_heads;
        let n_kv = self.cfg.n_kv_heads;
        let group = n_heads / n_kv;

        // 1. Attention
        rmsnorm(&sc.x, &blk.norm_attn, self.cfg.norm_eps, &mut sc.x_norm);
        blk.wq.matmul(&sc.x_norm, 1, &mut sc.q, threads);
        blk.wk.matmul(&sc.x_norm, 1, &mut sc.k, threads);
        blk.wv.matmul(&sc.x_norm, 1, &mut sc.v, threads);

        apply_rope(&mut sc.q, n_heads, hd, pos, self.cfg.rope_theta);
        apply_rope(&mut sc.k, n_kv, hd, pos, self.cfg.rope_theta);
        kv.write(slot, pos, &sc.k, &sc.v);

        let start = pos.saturating_sub(kv.cap - 1);
        let win_len = pos - start + 1;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        for h in 0..n_heads {
            let kvh = h / group;
            let q_off = h * hd;
            let mut max_s = f32::NEG_INFINITY;
            for (idx, p) in (start..=pos).enumerate() {
                let k_vec = kv.k_at(slot, p);
                let k_off = kvh * hd;
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot += sc.q[q_off + i] * k_vec[k_off + i];
                }
                let s = dot * inv_sqrt_d;
                sc.scores[idx] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for idx in 0..win_len {
                let e = (sc.scores[idx] - max_s).exp();
                sc.scores[idx] = e;
                sum_e += e;
            }
            let inv_sum = 1.0f32 / sum_e;
            for i in 0..hd {
                sc.attn_out[q_off + i] = 0.0;
            }
            for (idx, p) in (start..=pos).enumerate() {
                let w = sc.scores[idx] * inv_sum;
                let v_vec = kv.v_at(slot, p);
                let v_off = kvh * hd;
                for i in 0..hd {
                    sc.attn_out[q_off + i] += w * v_vec[v_off + i];
                }
            }
        }

        blk.wo.matmul(&sc.attn_out, 1, &mut sc.proj_out, threads);
        for i in 0..d {
            sc.x[i] += sc.proj_out[i];
        }

        // 2. SwiGLU FFN
        rmsnorm(&sc.x, &blk.norm_ffn, self.cfg.norm_eps, &mut sc.x_norm);
        blk.w_gate.matmul(&sc.x_norm, 1, &mut sc.gate, threads);
        blk.w_up.matmul(&sc.x_norm, 1, &mut sc.up, threads);
        for i in 0..self.cfg.hidden_dim {
            sc.gate[i] = silu(sc.gate[i]) * sc.up[i];
        }
        blk.w_down.matmul(&sc.gate, 1, &mut sc.proj_out, threads);
        for i in 0..d {
            sc.x[i] += sc.proj_out[i];
        }
    }

    /// Single-token decode step at position `pos` (zero heap allocation).
    pub fn forward_decode(
        &self,
        token: u32,
        pos: usize,
        kv: &mut KvCache,
        sc: &mut Scratch,
        threads: i32,
    ) {
        let d = self.cfg.dim;
        let tid = (token as usize) % self.cfg.vocab_size;
        sc.x.copy_from_slice(&self.tok_emb[tid * d..(tid + 1) * d]);

        let mut slot = 0usize;
        for blk in &self.prelude {
            self.run_block(blk, slot, pos, kv, sc, threads);
            slot += 1;
        }

        if self.cfg.loop_inject {
            sc.x_inject.copy_from_slice(&sc.x);
        }

        for lp in 0..self.cfg.n_loops {
            if lp > 0 {
                if self.cfg.loop_inject {
                    for i in 0..d {
                        sc.x[i] += self.loop_inject_scale * sc.x_inject[i];
                    }
                }
                if let Some(ref w) = self.loop_norm_w {
                    rmsnorm(&sc.x, w, self.cfg.norm_eps, &mut sc.x_norm);
                    sc.x.copy_from_slice(&sc.x_norm);
                }
            }
            for blk in &self.core {
                self.run_block(blk, slot, pos, kv, sc, threads);
                slot += 1;
            }
        }

        for blk in &self.coda {
            self.run_block(blk, slot, pos, kv, sc, threads);
            slot += 1;
        }

        rmsnorm(&sc.x, &self.final_norm, self.cfg.norm_eps, &mut sc.x_norm);
        self.lm_head.matmul(&sc.x_norm, 1, &mut sc.logits, threads);
    }

    /// Prefill a sequence of tokens starting at `start_pos`, leaving the last token's logits in `sc.logits`.
    pub fn forward_prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        sc: &mut Scratch,
        threads: i32,
    ) {
        for (i, &tok) in tokens.iter().enumerate() {
            self.forward_decode(tok, start_pos + i, kv, sc, threads);
        }
    }

    pub fn argmax_logit(logits: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }
}
