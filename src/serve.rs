//! Minimal zero-bloat OpenAI-compatible HTTP server (`127.0.0.1:8092/v1/chat/completions`)
//! built purely on `std::net::TcpListener`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

use crate::log::{json_str, log_event, peak_rss_bytes};
use crate::model::{KvCache, Model, Scratch};

fn extract_json_usize(body: &str, key: &str, default: usize) -> usize {
    let pat = format!("\"{}\"", key);
    if let Some(idx) = body.find(&pat) {
        let rest = &body[idx + pat.len()..];
        if let Some(colon) = rest.find(':') {
            let num_str: String = rest[colon + 1..]
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if let Ok(v) = num_str.parse::<usize>() {
                return v;
            }
        }
    }
    default
}

fn extract_last_content(body: &str) -> String {
    let pat = "\"content\"";
    if let Some(idx) = body.rfind(pat) {
        let rest = &body[idx + pat.len()..];
        if let Some(colon) = rest.find(':') {
            let after = rest[colon + 1..].trim_start();
            if let Some(stripped) = after.strip_prefix('"') {
                let mut out = String::new();
                let mut esc = false;
                for ch in stripped.chars() {
                    if esc {
                        match ch {
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            c => out.push(c),
                        }
                        esc = false;
                    } else if ch == '\\' {
                        esc = true;
                    } else if ch == '"' {
                        break;
                    } else {
                        out.push(ch);
                    }
                }
                return out;
            }
        }
    }
    String::new()
}

fn generate_reply(model: &Model, prompt: &str, max_tokens: usize, threads: i32) -> (String, usize, usize) {
    let mut kv = KvCache::new(&model.cfg);
    let mut sc = Scratch::new(&model.cfg);

    let prompt_tokens: Vec<u32> = if prompt.is_empty() {
        vec![1]
    } else {
        prompt.bytes().map(|b| (b as u32) % (model.cfg.vocab_size as u32)).collect()
    };

    model.forward_prefill(&prompt_tokens, 0, &mut kv, &mut sc, threads);
    let mut pos = prompt_tokens.len();
    let mut out_bytes = Vec::with_capacity(max_tokens);
    let mut next_tok = Model::argmax_logit(&sc.logits);

    for _ in 0..max_tokens {
        let ch = (32 + (next_tok % 95)) as u8;
        out_bytes.push(ch);
        model.forward_decode(next_tok, pos, &mut kv, &mut sc, threads);
        pos += 1;
        next_tok = Model::argmax_logit(&sc.logits);
    }

    let text = String::from_utf8_lossy(&out_bytes).into_owned();
    (text, prompt_tokens.len(), out_bytes.len())
}

fn handle_client(mut stream: TcpStream, model: &Model, threads: i32) {
    let t0 = Instant::now();
    let mut buf = vec![0u8; 65536];
    let n = match stream.read(&mut buf) {
        Ok(0) | Err(_) => return,
        Ok(n) => n,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let parts: Vec<&str> = first_line.split_whitespace().collect();
    let (method, path) = (parts.first().copied().unwrap_or(""), parts.get(1).copied().unwrap_or(""));

    let (status, resp_body) = if method == "GET" && path == "/health" {
        (
            "200 OK",
            format!(
                "{{\"status\":\"ok\",\"fmt\":{},\"rss_bytes\":{}}}",
                json_str(model.fmt.as_str()),
                peak_rss_bytes()
            ),
        )
    } else if method == "POST" && path == "/v1/chat/completions" {
        let body = req.split("\r\n\r\n").nth(1).unwrap_or("");
        let max_tokens = extract_json_usize(body, "max_tokens", 16).clamp(1, 256);
        let prompt = extract_last_content(body);
        let (reply, pt, ct) = generate_reply(model, &prompt, max_tokens, threads);
        let json = format!(
            "{{\"id\":\"chatcmpl-little-infer\",\"object\":\"chat.completion\",\"model\":\"little-infer\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"length\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            json_str(&reply),
            pt,
            ct,
            pt + ct
        );
        log_event(
            "http_chat_completion",
            &[
                ("prompt_tokens", format!("{}", pt)),
                ("completion_tokens", format!("{}", ct)),
                ("elapsed_ms", format!("{:.2}", t0.elapsed().as_secs_f64() * 1000.0)),
                ("peak_rss_bytes", format!("{}", peak_rss_bytes())),
            ],
        );
        ("200 OK", json)
    } else {
        ("404 Not Found", "{\"error\":\"not found\"}".to_string())
    };

    let response = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        resp_body.len(),
        resp_body
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

pub fn serve(model: Arc<Model>, addr: &str, threads: i32, max_requests: Option<usize>) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
    log_event(
        "serve_start",
        &[
            ("addr", json_str(&local_addr.to_string())),
            ("fmt", json_str(model.fmt.as_str())),
            ("weight_bytes", format!("{}", model.weight_bytes())),
        ],
    );

    let mut handled = 0usize;
    for stream in listener.incoming() {
        if let Ok(s) = stream {
            handle_client(s, &model, threads);
            handled += 1;
            if let Some(max_r) = max_requests {
                if handled >= max_r {
                    break;
                }
            }
        }
    }
    Ok(())
}
