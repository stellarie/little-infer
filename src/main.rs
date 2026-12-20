use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use little_infer::format::{load_model, save_model};
use little_infer::gemm::{abi_version, max_threads, WeightFmt};
use little_infer::log::{json_str, log_event, peak_rss_bytes};
use little_infer::model::{Config, KvCache, Model, Scratch};
use little_infer::serve::serve;
use little_infer::train::{run_vk_train, TrainConfig};

fn default_cfg(loops: usize) -> Config {
    Config {
        vocab_size: 256,
        dim: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 32,
        hidden_dim: 256,
        n_prelude: 1,
        n_core: 1,
        n_coda: 1,
        n_loops: loops,
        max_seq_len: 128,
        rope_theta: 10000.0,
        norm_eps: 1e-5,
        loop_norm: true,
        loop_inject: true,
    }
}

fn parse_fmt(s: &str) -> Result<WeightFmt, String> {
    match s {
        "f32" => Ok(WeightFmt::F32),
        "q8" => Ok(WeightFmt::Q8),
        "t2" => Ok(WeightFmt::T2),
        _ => Err(format!("unknown format '{}'; expected f32|q8|t2", s)),
    }
}

fn usage() {
    eprintln!("Usage: little-infer <serve|train|bench|export> [options]");
    eprintln!("  serve  [--addr 127.0.0.1:8092] [--model path] [--fmt t2|q8|f32] [--loops N]");
    eprintln!("  train  [--steps N] [--loops N] [--vk-root vulkan]");
    eprintln!("  bench  [--fmt t2|q8|f32] [--loops N] [--tokens N]");
    eprintln!("  export [--fmt t2|q8|f32] [--loops N] --out <path>");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        std::process::exit(1);
    }

    let threads = max_threads().max(1);
    log_event(
        "startup",
        &[
            ("cmd", json_str(&args[1])),
            ("gemm_abi", format!("{}", abi_version())),
            ("threads", format!("{}", threads)),
        ],
    );

    let res: Result<(), String> = match args[1].as_str() {
        "serve" => {
            let mut addr = "127.0.0.1:8092".to_string();
            let mut model_path: Option<PathBuf> = None;
            let mut fmt = WeightFmt::T2;
            let mut loops = 2usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--addr" if i + 1 < args.len() => { addr = args[i + 1].clone(); i += 2; }
                    "--model" if i + 1 < args.len() => { model_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--fmt" if i + 1 < args.len() => { fmt = parse_fmt(&args[i + 1]).unwrap(); i += 2; }
                    "--loops" if i + 1 < args.len() => { loops = args[i + 1].parse().unwrap_or(2); i += 2; }
                    _ => { i += 1; }
                }
            }
            let model = match model_path {
                Some(p) => load_model(&p),
                None => Model::init_random(default_cfg(loops), fmt, 42),
            };
            model.and_then(|m| serve(Arc::new(m), &addr, threads, None))
        }
        "train" => {
            let mut cfg = TrainConfig::default();
            let mut vk_root = PathBuf::from("vulkan");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" if i + 1 < args.len() => { cfg.steps = args[i + 1].parse().unwrap_or(5); i += 2; }
                    "--loops" if i + 1 < args.len() => { cfg.n_loops = args[i + 1].parse().unwrap_or(2); i += 2; }
                    "--vk-root" if i + 1 < args.len() => { vk_root = PathBuf::from(&args[i + 1]); i += 2; }
                    _ => { i += 1; }
                }
            }
            run_vk_train(&vk_root, &cfg).map(|_| ())
        }
        "bench" => {
            let mut fmt = WeightFmt::T2;
            let mut loops = 2usize;
            let mut tokens = 64usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--fmt" if i + 1 < args.len() => { fmt = parse_fmt(&args[i + 1]).unwrap(); i += 2; }
                    "--loops" if i + 1 < args.len() => { loops = args[i + 1].parse().unwrap_or(2); i += 2; }
                    "--tokens" if i + 1 < args.len() => { tokens = args[i + 1].parse().unwrap_or(64); i += 2; }
                    _ => { i += 1; }
                }
            }
            Model::init_random(default_cfg(loops), fmt, 42).map(|m| {
                let mut kv = KvCache::new(&m.cfg);
                let mut sc = Scratch::new(&m.cfg);
                let t0 = Instant::now();
                let mut tok = 1u32;
                for pos in 0..tokens {
                    m.forward_decode(tok, pos, &mut kv, &mut sc, threads);
                    tok = Model::argmax_logit(&sc.logits);
                }
                let dt = t0.elapsed().as_secs_f64();
                let tok_s = tokens as f64 / dt.max(1e-9);
                log_event(
                    "bench_decode",
                    &[
                        ("fmt", json_str(fmt.as_str())),
                        ("loops", format!("{}", loops)),
                        ("tokens", format!("{}", tokens)),
                        ("tok_per_sec", format!("{:.1}", tok_s)),
                        ("weight_bytes", format!("{}", m.weight_bytes())),
                        ("peak_rss_bytes", format!("{}", peak_rss_bytes())),
                    ],
                );
            })
        }
        "export" => {
            let mut fmt = WeightFmt::T2;
            let mut loops = 2usize;
            let mut out = PathBuf::from("model.linf");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--fmt" if i + 1 < args.len() => { fmt = parse_fmt(&args[i + 1]).unwrap(); i += 2; }
                    "--loops" if i + 1 < args.len() => { loops = args[i + 1].parse().unwrap_or(2); i += 2; }
                    "--out" if i + 1 < args.len() => { out = PathBuf::from(&args[i + 1]); i += 2; }
                    _ => { i += 1; }
                }
            }
            Model::init_random(default_cfg(loops), fmt, 42).and_then(|m| {
                let bytes = save_model(&m, &out)?;
                log_event(
                    "export_done",
                    &[
                        ("path", json_str(&out.display().to_string())),
                        ("fmt", json_str(fmt.as_str())),
                        ("bytes", format!("{}", bytes)),
                    ],
                );
                Ok(())
            })
        }
        _ => {
            usage();
            Err(format!("unknown subcommand '{}'", args[1]))
        }
    };

    if let Err(e) = res {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}
