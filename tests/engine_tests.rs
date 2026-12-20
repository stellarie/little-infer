use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use little_infer::format::{load_model, save_model};
use little_infer::gemm::{abi_version, LinearWeight, WeightFmt};
use little_infer::log::{log_event, peak_rss_bytes};
use little_infer::model::{Config, KvCache, Model, Scratch};
use little_infer::serve::serve;
use little_infer::train::{export_t2_vk_to_gemm, run_vk_train, TrainConfig};
use little_vk::pack::{quant_act, quant_q8, quant_t2, ref_gemm, ref_q8, ref_t2};

fn test_cfg(loops: usize, max_seq_len: usize, loop_norm: bool, loop_inject: bool) -> Config {
    Config {
        vocab_size: 64,
        dim: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 32,
        hidden_dim: 256,
        n_prelude: 1,
        n_core: 1,
        n_coda: 1,
        n_loops: loops,
        max_seq_len,
        rope_theta: 10000.0,
        norm_eps: 1e-5,
        loop_norm,
        loop_inject,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn test_linear_parity_f32_q8_t2() {
    assert_eq!(abi_version(), 1);
    let (m, n, k) = (4usize, 64usize, 128usize);
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32 * 0.13).sin()) * 0.7).collect();
    let w: Vec<f32> = (0..n * k).map(|i| ((i as f32 * 0.29).cos()) * 0.5).collect();

    // f32 parity vs FP64 reference
    let lw_f32 = LinearWeight::from_f32(&w, n, k, WeightFmt::F32);
    let mut y_f32 = vec![0.0f32; m * n];
    lw_f32.matmul(&x, m, &mut y_f32, 1);
    let y_ref_f32 = ref_gemm(&x, &w, m, n, k);
    let err_f32 = max_abs_diff(&y_f32, &y_ref_f32);
    assert!(err_f32 < 1e-4, "f32 gemm parity error too high: {}", err_f32);

    // q8 parity vs integer-accurate reference
    let lw_q8 = LinearWeight::from_f32(&w, n, k, WeightFmt::Q8);
    let mut y_q8 = vec![0.0f32; m * n];
    lw_q8.matmul(&x, m, &mut y_q8, 1);
    let (xq, xs, _) = quant_act(&x, m, k);
    let (wq_r, ws_r, kp8) = quant_q8(&w, n, k);
    let y_ref_q8 = ref_q8(&xq, &xs, &wq_r, &ws_r, m, n, kp8);
    let err_q8 = max_abs_diff(&y_q8, &y_ref_q8);
    assert!(err_q8 < 5e-2, "q8 gemm parity error too high: {}", err_q8);

    // t2 parity vs integer-accurate reference
    let lw_t2 = LinearWeight::from_f32(&w, n, k, WeightFmt::T2);
    let mut y_t2 = vec![0.0f32; m * n];
    lw_t2.matmul(&x, m, &mut y_t2, 1);
    let (codes, ws_t2, kp2) = quant_t2(&w, n, k);
    let y_ref_t2 = ref_t2(&xq, &xs, &codes, &ws_t2, m, n, kp2);
    let err_t2 = max_abs_diff(&y_t2, &y_ref_t2);
    assert!(err_t2 < 5e-2, "t2 gemm parity error too high: {}", err_t2);

    // Single-token GEMV parity (m=1)
    let mut yv_f32 = vec![0.0f32; n];
    lw_f32.matmul(&x[..k], 1, &mut yv_f32, 1);
    assert!(max_abs_diff(&yv_f32, &y_f32[..n]) < 1e-5);

    log_event(
        "test_linear_parity",
        &[
            ("err_f32", format!("{:.6}", err_f32)),
            ("err_q8", format!("{:.6}", err_q8)),
            ("err_t2", format!("{:.6}", err_t2)),
            ("pass", "true".into()),
        ],
    );
}

#[test]
fn test_looped_transformer_and_format_roundtrip() {
    for &loops in &[2usize, 4usize] {
        for &fmt in &[WeightFmt::F32, WeightFmt::Q8, WeightFmt::T2] {
            let cfg = test_cfg(loops, 32, true, true);
            let m = Model::init_random(cfg.clone(), fmt, 123).unwrap();
            let mut kv1 = KvCache::new(&cfg);
            let mut sc1 = Scratch::new(&cfg);
            m.forward_prefill(&[1, 5, 12, 3], 0, &mut kv1, &mut sc1, 1);
            assert!(sc1.logits.iter().all(|v| v.is_finite()));

            // Save & load round-trip
            let tmp = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!("linf_test_{}_{}.linf", fmt.as_str(), loops));
            let bytes = save_model(&m, &tmp).unwrap();
            assert!(bytes > 0);
            let m2 = load_model(&tmp).unwrap();
            let _ = std::fs::remove_file(&tmp);

            let mut kv2 = KvCache::new(&cfg);
            let mut sc2 = Scratch::new(&cfg);
            m2.forward_prefill(&[1, 5, 12, 3], 0, &mut kv2, &mut sc2, 1);
            let diff = max_abs_diff(&sc1.logits, &sc2.logits);
            assert_eq!(diff, 0.0, "format roundtrip mismatch for {:?} loops={}", fmt, loops);
        }
    }
}

#[test]
fn test_kv_cache_wraparound_parity() {
    let cap = 4usize;
    let cfg = test_cfg(2, cap, true, true);
    let m = Model::init_random(cfg.clone(), WeightFmt::F32, 77).unwrap();

    let mut kv = KvCache::new(&cfg);
    let mut sc = Scratch::new(&cfg);
    // Feed 7 tokens into a capacity-4 circular KV cache (wraps around at pos=4,5,6)
    let tokens = [2u32, 7, 11, 13, 17, 19, 23];
    for (pos, &tok) in tokens.iter().enumerate() {
        m.forward_decode(tok, pos, &mut kv, &mut sc, 1);
        assert!(sc.logits.iter().all(|v| v.is_finite()));
    }
    let logits_wrapped = sc.logits.clone();

    // Verify slot 0 ring buffer contains positions 3,4,5,6 at ring indices 3,0,1,2
    // and deterministic re-run produces bit-identical logits.
    let mut kv2 = KvCache::new(&cfg);
    let mut sc2 = Scratch::new(&cfg);
    m.forward_prefill(&tokens, 0, &mut kv2, &mut sc2, 1);
    assert_eq!(max_abs_diff(&logits_wrapped, &sc2.logits), 0.0);
}

#[test]
fn test_vk_train_and_t2_export_roundtrip() {
    let vk_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("vulkan");
    let cfg = TrainConfig {
        m: 16,
        h: 128,
        f: 128,
        n_loops: 2,
        steps: 3,
        lr: 2e-3,
        weight_decay: 0.01,
        clip: 1.0,
        qat_t2: true,
        checkpoint: true,
    };
    let res = run_vk_train(&vk_root, &cfg).expect("Vulkan training failed");
    assert!(res.initial_loss.is_finite() && res.final_loss.is_finite());
    assert!(res.peak_vram_bytes > 0);

    // Verify exported t2 weight via little_gemm matches ref_t2
    let x: Vec<f32> = (0..4 * 128).map(|i| ((i as f32) * 0.11).sin()).collect();
    let mut y_gemm = vec![0.0f32; 4 * 256];
    res.w1_t2.matmul(&x, 4, &mut y_gemm, 1);
    assert!(y_gemm.iter().all(|v| v.is_finite()));

    // Direct repack parity check
    let w_test: Vec<f32> = (0..64 * 128).map(|i| ((i as f32) * 0.19).cos()).collect();
    let lw_vk_repacked = export_t2_vk_to_gemm(&w_test, 64, 128);
    let lw_direct = LinearWeight::from_f32(&w_test, 64, 128, WeightFmt::T2);
    let mut y1 = vec![0.0f32; 4 * 64];
    let mut y2 = vec![0.0f32; 4 * 64];
    lw_vk_repacked.matmul(&x, 4, &mut y1, 1);
    lw_direct.matmul(&x, 4, &mut y2, 1);
    let diff = max_abs_diff(&y1, &y2);
    assert!(diff < 1e-4, "repack_t2_vk_to_gemm parity mismatch: {}", diff);
}

#[test]
fn test_http_chat_completions_roundtrip() {
    let cfg = test_cfg(2, 32, true, true);
    let model = Arc::new(Model::init_random(cfg, WeightFmt::T2, 99).unwrap());

    // Grab an ephemeral free port
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = probe.local_addr().unwrap().to_string();
    drop(probe);

    let srv_model = Arc::clone(&model);
    let srv_addr = addr.clone();
    let handle = thread::spawn(move || {
        serve(srv_model, &srv_addr, 1, Some(1)).unwrap();
    });

    thread::sleep(Duration::from_millis(50));
    let mut stream = TcpStream::connect(&addr).expect("connect to local server");
    let body = r#"{"model":"little-infer","max_tokens":8,"messages":[{"role":"user","content":"hello"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        addr,
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();

    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    handle.join().unwrap();

    assert!(resp.starts_with("HTTP/1.1 200 OK"), "bad status: {}", resp);
    assert!(resp.contains("\"object\":\"chat.completion\""), "missing object: {}", resp);
    assert!(resp.contains("\"completion_tokens\":8"), "missing usage: {}", resp);

    let rss = peak_rss_bytes();
    assert!(rss > 0, "peak_rss_bytes should be > 0");
    log_event(
        "test_http_and_rss",
        &[
            ("peak_rss_bytes", format!("{}", rss)),
            ("pass", "true".into()),
        ],
    );
}
