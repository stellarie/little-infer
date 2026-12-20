//! Compact binary model format (`LINF` v1) supporting f32, q8, and t2 weights.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::gemm::{LinearWeight, WeightFmt};
use crate::model::{Block, Config, Model};

const MAGIC: &[u8; 4] = b"LINF";
const VERSION: u32 = 1;

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_f32<W: Write>(w: &mut W, v: f32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}

fn write_f32_slice<W: Write>(w: &mut W, s: &[f32]) -> Result<(), String> {
    write_u32(w, s.len() as u32)?;
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    w.write_all(bytes).map_err(|e| e.to_string())
}
fn read_f32_vec<R: Read>(r: &mut R) -> Result<Vec<f32>, String> {
    let len = read_u32(r)? as usize;
    let mut out = vec![0.0f32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4) };
    r.read_exact(bytes).map_err(|e| e.to_string())?;
    Ok(out)
}

fn write_u16_slice<W: Write>(w: &mut W, s: &[u16]) -> Result<(), String> {
    write_u32(w, s.len() as u32)?;
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) };
    w.write_all(bytes).map_err(|e| e.to_string())
}
fn read_u16_vec<R: Read>(r: &mut R) -> Result<Vec<u16>, String> {
    let len = read_u32(r)? as usize;
    let mut out = vec![0u16; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 2) };
    r.read_exact(bytes).map_err(|e| e.to_string())?;
    Ok(out)
}

fn write_linear<W: Write>(w: &mut W, lw: &LinearWeight) -> Result<(), String> {
    let (n, k) = lw.shape();
    w.write_all(&[lw.fmt() as u8]).map_err(|e| e.to_string())?;
    write_u32(w, n as u32)?;
    write_u32(w, k as u32)?;
    match lw {
        LinearWeight::F32 { packed, .. } => write_f32_slice(w, packed),
        LinearWeight::Q8 { wq, ws, .. } => {
            write_u32(w, wq.len() as u32)?;
            let bytes = unsafe { std::slice::from_raw_parts(wq.as_ptr() as *const u8, wq.len()) };
            w.write_all(bytes).map_err(|e| e.to_string())?;
            write_u16_slice(w, ws)
        }
        LinearWeight::T2 { wp, ws, .. } => {
            write_u32(w, wp.len() as u32)?;
            w.write_all(wp).map_err(|e| e.to_string())?;
            write_u16_slice(w, ws)
        }
    }
}

fn read_linear<R: Read>(r: &mut R) -> Result<LinearWeight, String> {
    let mut fb = [0u8; 1];
    r.read_exact(&mut fb).map_err(|e| e.to_string())?;
    let fmt = WeightFmt::from_u8(fb[0])?;
    let n = read_u32(r)? as usize;
    let k = read_u32(r)? as usize;
    match fmt {
        WeightFmt::F32 => Ok(LinearWeight::F32 { n, k, packed: read_f32_vec(r)? }),
        WeightFmt::Q8 => {
            let len = read_u32(r)? as usize;
            let mut wq = vec![0i8; len];
            let bytes = unsafe { std::slice::from_raw_parts_mut(wq.as_mut_ptr() as *mut u8, len) };
            r.read_exact(bytes).map_err(|e| e.to_string())?;
            let ws = read_u16_vec(r)?;
            Ok(LinearWeight::Q8 { n, k, wq, ws })
        }
        WeightFmt::T2 => {
            let len = read_u32(r)? as usize;
            let mut wp = vec![0u8; len];
            r.read_exact(&mut wp).map_err(|e| e.to_string())?;
            let ws = read_u16_vec(r)?;
            Ok(LinearWeight::T2 { n, k, wp, ws })
        }
    }
}

fn write_block<W: Write>(w: &mut W, b: &Block) -> Result<(), String> {
    write_f32_slice(w, &b.norm_attn)?;
    write_linear(w, &b.wq)?;
    write_linear(w, &b.wk)?;
    write_linear(w, &b.wv)?;
    write_linear(w, &b.wo)?;
    write_f32_slice(w, &b.norm_ffn)?;
    write_linear(w, &b.w_gate)?;
    write_linear(w, &b.w_up)?;
    write_linear(w, &b.w_down)?;
    Ok(())
}

fn read_block<R: Read>(r: &mut R) -> Result<Block, String> {
    Ok(Block {
        norm_attn: read_f32_vec(r)?,
        wq: read_linear(r)?,
        wk: read_linear(r)?,
        wv: read_linear(r)?,
        wo: read_linear(r)?,
        norm_ffn: read_f32_vec(r)?,
        w_gate: read_linear(r)?,
        w_up: read_linear(r)?,
        w_down: read_linear(r)?,
    })
}

pub fn save_model(model: &Model, path: &Path) -> Result<u64, String> {
    let f = File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    w.write_all(MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut w, VERSION)?;
    w.write_all(&[model.fmt as u8]).map_err(|e| e.to_string())?;

    let c = &model.cfg;
    for &v in &[
        c.vocab_size, c.dim, c.n_heads, c.n_kv_heads, c.head_dim,
        c.hidden_dim, c.n_prelude, c.n_core, c.n_coda, c.n_loops, c.max_seq_len,
    ] {
        write_u32(&mut w, v as u32)?;
    }
    write_f32(&mut w, c.rope_theta)?;
    write_f32(&mut w, c.norm_eps)?;
    let flags = (c.loop_norm as u8) | ((c.loop_inject as u8) << 1);
    w.write_all(&[flags]).map_err(|e| e.to_string())?;
    write_f32(&mut w, model.loop_inject_scale)?;

    write_f32_slice(&mut w, &model.tok_emb)?;
    for b in &model.prelude {
        write_block(&mut w, b)?;
    }
    for b in &model.core {
        write_block(&mut w, b)?;
    }
    for b in &model.coda {
        write_block(&mut w, b)?;
    }
    if let Some(ref lnw) = model.loop_norm_w {
        write_f32_slice(&mut w, lnw)?;
    }
    write_f32_slice(&mut w, &model.final_norm)?;
    write_linear(&mut w, &model.lm_head)?;

    w.flush().map_err(|e| e.to_string())?;
    let meta = std::fs::metadata(path).map_err(|e| e.to_string())?;
    Ok(meta.len())
}

pub fn load_model(path: &Path) -> Result<Model, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != MAGIC {
        return Err("invalid LINF magic".into());
    }
    let ver = read_u32(&mut r)?;
    if ver != VERSION {
        return Err(format!("unsupported LINF version: {}", ver));
    }
    let mut fb = [0u8; 1];
    r.read_exact(&mut fb).map_err(|e| e.to_string())?;
    let fmt = WeightFmt::from_u8(fb[0])?;

    let cfg = Config {
        vocab_size: read_u32(&mut r)? as usize,
        dim: read_u32(&mut r)? as usize,
        n_heads: read_u32(&mut r)? as usize,
        n_kv_heads: read_u32(&mut r)? as usize,
        head_dim: read_u32(&mut r)? as usize,
        hidden_dim: read_u32(&mut r)? as usize,
        n_prelude: read_u32(&mut r)? as usize,
        n_core: read_u32(&mut r)? as usize,
        n_coda: read_u32(&mut r)? as usize,
        n_loops: read_u32(&mut r)? as usize,
        max_seq_len: read_u32(&mut r)? as usize,
        rope_theta: read_f32(&mut r)?,
        norm_eps: read_f32(&mut r)?,
        loop_norm: false,
        loop_inject: false,
    };
    let mut fl = [0u8; 1];
    r.read_exact(&mut fl).map_err(|e| e.to_string())?;
    let cfg = Config {
        loop_norm: (fl[0] & 1) != 0,
        loop_inject: (fl[0] & 2) != 0,
        ..cfg
    };
    cfg.validate()?;
    let loop_inject_scale = read_f32(&mut r)?;

    let tok_emb = read_f32_vec(&mut r)?;
    let mut prelude = Vec::with_capacity(cfg.n_prelude);
    for _ in 0..cfg.n_prelude {
        prelude.push(read_block(&mut r)?);
    }
    let mut core = Vec::with_capacity(cfg.n_core);
    for _ in 0..cfg.n_core {
        core.push(read_block(&mut r)?);
    }
    let mut coda = Vec::with_capacity(cfg.n_coda);
    for _ in 0..cfg.n_coda {
        coda.push(read_block(&mut r)?);
    }
    let loop_norm_w = if cfg.loop_norm { Some(read_f32_vec(&mut r)?) } else { None };
    let final_norm = read_f32_vec(&mut r)?;
    let lm_head = read_linear(&mut r)?;

    Ok(Model {
        cfg,
        fmt,
        tok_emb,
        prelude,
        core,
        coda,
        loop_norm_w,
        loop_inject_scale,
        final_norm,
        lm_head,
    })
}
