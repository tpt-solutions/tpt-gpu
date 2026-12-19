//! `tpt-serve` — OpenAI-compatible HTTP server for TPT GPU LLM inference.
//!
//! Usage:
//!   tpt-serve --model <path> [--host 127.0.0.1] [--port 8080] [--api-key <key>]
//!
//! Loads a GGUF/TPTF model via the `tpt-gpu-runtime` `LlmInference` engine and
//! serves OpenAI-compatible endpoints (`/health`, `/v1/models`,
//! `/v1/completions`, `/v1/chat/completions`). See `server.rs` for details.
//!
//! The API key may also be supplied via the `TPT_SERVE_API_KEY` environment
//! variable (preferred, so it does not appear in process listings). A key is
//! required whenever `--host` is not a loopback address.

mod metrics;
mod server;
mod tokenizer;

use std::path::Path;
use std::sync::{Arc, Mutex};

use tpt_gpu_runtime::{GpuInferenceEngine, LlmInference};

const USAGE: &str =
    "Usage: tpt-serve --model <path> [--host 127.0.0.1] [--port 8080] [--api-key <key>]";

fn is_loopback(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut api_key: Option<String> = std::env::var("TPT_SERVE_API_KEY")
        .ok()
        .filter(|k| !k.is_empty());

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                if let Some(v) = args.get(i + 1) {
                    model_path = Some(v.clone());
                }
                i += 2;
            }
            "--host" => {
                if let Some(v) = args.get(i + 1) {
                    host = v.clone();
                }
                i += 2;
            }
            "--port" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    port = v;
                }
                i += 2;
            }
            "--api-key" => {
                if let Some(v) = args.get(i + 1) {
                    api_key = Some(v.clone());
                }
                i += 2;
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                println!(
                    "  TPT_SERVE_API_KEY  API key, read from the environment instead of --api-key"
                );
                return;
            }
            _ => i += 1,
        }
    }

    let model = match model_path {
        Some(m) => m,
        None => {
            eprintln!("tpt-serve: error: --model <path> is required");
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };

    if !is_loopback(&host) && api_key.is_none() {
        eprintln!(
            "tpt-serve: error: refusing to bind to non-loopback host `{host}` without an API key"
        );
        eprintln!("Set --api-key <key> or TPT_SERVE_API_KEY, or bind to 127.0.0.1.");
        std::process::exit(2);
    }

    eprintln!("tpt-serve: loading model from {model}");
    let engine = match GpuInferenceEngine::load(Path::new(&model)) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("tpt-serve: failed to load model: {e}");
            std::process::exit(1);
        }
    };
    let vocab = engine.model_info().vocab_size;
    eprintln!("tpt-serve: model loaded (vocab={vocab})");

    let state = Arc::new(Mutex::new(engine));
    if let Err(e) = server::run(state, &model, &host, port, api_key) {
        eprintln!("tpt-serve: server error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::is_loopback;

    #[test]
    fn loopback_detection() {
        assert!(is_loopback("127.0.0.1"));
        assert!(is_loopback("localhost"));
        assert!(is_loopback("::1"));
        assert!(!is_loopback("0.0.0.0"));
        assert!(!is_loopback("192.168.1.10"));
    }
}
