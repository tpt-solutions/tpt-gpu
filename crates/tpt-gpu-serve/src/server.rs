//! OpenAI-compatible HTTP server for TPT GPU LLM inference.
//!
//! Implements a small, dependencies-free HTTP/1.1 server (built on `std::net`)
//! exposing the subset of the OpenAI REST API needed to drive the runtime from
//! standard OpenAI client libraries:
//!
//! - `GET  /health`
//! - `GET  /metrics` (Prometheus text format, requires the API key when set)
//! - `GET  /v1/models`
//! - `POST /v1/completions`
//! - `POST /v1/chat/completions`
//!
//! Sampling request fields: `temperature` (0–2), `top_p` (0–1], `top_k`,
//! `repetition_penalty` (0–10], `seed`, and `stop` (up to 4 strings). Omitted
//! fields keep the model's defaults. `finish_reason` is `"stop"` when a stop
//! sequence ends generation, otherwise `"length"`.
//!
//! Both streaming (`stream: true`, Server-Sent Events) and non-streaming
//! responses are supported. Tokenization uses the model's real GGUF tokenizer
//! (parsed by `tpt_gpu_runtime::Tokenizer`) when present, falling back to the
//! placeholder [`WordTokenizer`] for models without one (e.g. TPTF files).
//!
//! Hardening (see `todo.md` Phase 17, B2):
//! - Request headers are capped at [`MAX_HEADER_BYTES`] and bodies at
//!   [`MAX_BODY_BYTES`]; oversized requests get 431 / 413 without buffering.
//! - Chunked transfer encoding is rejected (501) instead of being mis-framed.
//! - Socket read/write timeouts bound how long a slow client can hold a thread.
//! - Concurrent connections are capped at [`MAX_CONCURRENT_CONNS`]; excess
//!   connections receive 503 immediately.
//! - An optional bearer token (`--api-key`) guards every route except `/health`.
//! - A poisoned engine mutex is recovered rather than propagating a panic.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tpt_gpu_runtime::{GpuInferenceEngine, LlmInference, SamplingConfig, Tokenizer};

use crate::tokenizer::WordTokenizer;

/// Maximum size of the request line plus headers, in bytes.
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Maximum accepted `Content-Length`, in bytes.
pub const MAX_BODY_BYTES: usize = 1024 * 1024;
/// Maximum number of connections served concurrently.
pub const MAX_CONCURRENT_CONNS: usize = 64;
const READ_TIMEOUT: Duration = Duration::from_secs(15);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

/// Common interface implemented by both the real [`Tokenizer`] and the
/// placeholder [`WordTokenizer`] so `handle_completion` can treat them uniformly.
trait TokenCodec {
    fn encode(&mut self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
}

impl TokenCodec for WordTokenizer {
    fn encode(&mut self, text: &str) -> Vec<u32> {
        WordTokenizer::encode(self, text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        WordTokenizer::decode(self, ids)
    }
}

impl TokenCodec for Tokenizer {
    fn encode(&mut self, text: &str) -> Vec<u32> {
        Tokenizer::encode(self, text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        Tokenizer::decode(self, ids)
    }
}

/// A parsed HTTP request. Header names are lower-cased.
#[derive(Debug)]
struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request could not be read. `Status` maps to an HTTP error response.
#[derive(Debug)]
enum ReadError {
    Status(u16, &'static str),
    Io(std::io::Error),
}

use crate::metrics;

/// Decrements the active-connection gauge when a connection thread ends.
struct ConnGuard;

impl Drop for ConnGuard {
    fn drop(&mut self) {
        metrics::close_connection();
    }
}

/// Records the handling time of one request when it goes out of scope, so every
/// early return is counted.
struct LatencyGuard(Instant);

impl Drop for LatencyGuard {
    fn drop(&mut self) {
        metrics::record_latency(self.0.elapsed());
    }
}

/// Bind the server and handle connections until the process exits.
///
/// `api_key`, when set, requires `Authorization: Bearer <key>` on every route
/// except `GET /health`.
pub fn run(
    state: Arc<Mutex<GpuInferenceEngine>>,
    model_name: &str,
    host: &str,
    port: u16,
    api_key: Option<String>,
) -> std::io::Result<()> {
    let listener = TcpListener::bind((host, port))?;
    let auth = if api_key.is_some() {
        "enabled"
    } else {
        "disabled"
    };
    eprintln!("tpt-serve: listening on http://{host}:{port} (api key auth {auth})");
    let api_key: Option<Arc<str>> = api_key.map(Arc::from);
    for accepted in listener.incoming() {
        let mut s = match accepted {
            Ok(s) => s,
            Err(_) => continue,
        };
        // Only this accept loop opens connections, so check-then-open cannot race.
        if metrics::active_connections() >= MAX_CONCURRENT_CONNS {
            let _ = s.set_write_timeout(Some(WRITE_TIMEOUT));
            let _ = respond_error(&mut s, 503, "server busy, retry later");
            continue;
        }
        metrics::open_connection();
        let guard = ConnGuard;
        let st = Arc::clone(&state);
        let m = model_name.to_string();
        let key = api_key.clone();
        std::thread::spawn(move || {
            let _guard = guard;
            if let Err(e) = handle_connection(s, &st, &m, key.as_deref()) {
                eprintln!("tpt-serve: connection error: {e}");
            }
        });
    }
    Ok(())
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Read one request from the stream, enforcing the header and body limits.
/// Returns `Ok(None)` if the peer closed the connection before sending anything.
fn read_request(stream: &mut TcpStream) -> Result<Option<Request>, ReadError> {
    let mut raw: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_subslice(&raw, b"\r\n\r\n") {
            break pos;
        }
        if raw.len() >= MAX_HEADER_BYTES {
            return Err(ReadError::Status(431, "request headers too large"));
        }
        let n = stream.read(&mut chunk).map_err(ReadError::Io)?;
        if n == 0 {
            return if raw.is_empty() {
                Ok(None)
            } else {
                Err(ReadError::Status(400, "incomplete request headers"))
            };
        }
        raw.extend_from_slice(&chunk[..n]);
    };
    if header_end > MAX_HEADER_BYTES {
        return Err(ReadError::Status(431, "request headers too large"));
    }

    let head = std::str::from_utf8(&raw[..header_end])
        .map_err(|_| ReadError::Status(400, "request headers are not valid UTF-8"))?;
    let mut lines = head.split("\r\n");
    let mut parts = lines.next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    if method.is_empty() || path.is_empty() {
        return Err(ReadError::Status(400, "malformed request line"));
    }

    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();

    if headers.iter().any(|(k, _)| k == "transfer-encoding") {
        return Err(ReadError::Status(501, "transfer-encoding is not supported"));
    }

    let content_length = match headers.iter().find(|(k, _)| k == "content-length") {
        None => 0,
        Some((_, v)) => v
            .parse::<usize>()
            .map_err(|_| ReadError::Status(400, "invalid content-length"))?,
    };
    if content_length > MAX_BODY_BYTES {
        return Err(ReadError::Status(413, "request body too large"));
    }

    // Bytes after the header block that arrived in the same read are body bytes.
    let mut body: Vec<u8> = raw[header_end + 4..].to_vec();
    body.truncate(content_length);
    while body.len() < content_length {
        let n = stream.read(&mut chunk).map_err(ReadError::Io)?;
        if n == 0 {
            return Err(ReadError::Status(400, "incomplete request body"));
        }
        let need = content_length - body.len();
        body.extend_from_slice(&chunk[..n.min(need)]);
    }

    Ok(Some(Request {
        method,
        path,
        headers,
        body,
    }))
}

/// Constant-time byte comparison so the key check does not leak its prefix length.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn is_authorized(req: &Request, key: &str) -> bool {
    let Some(value) = req.header("authorization") else {
        return false;
    };
    let token = match value.get(..7) {
        Some(prefix) if prefix.eq_ignore_ascii_case("bearer ") => &value[7..],
        _ => return false,
    };
    constant_time_eq(token.trim().as_bytes(), key.as_bytes())
}

fn lock_engine(state: &Arc<Mutex<GpuInferenceEngine>>) -> MutexGuard<'_, GpuInferenceEngine> {
    // A panic in one request must not take the whole server down; the engine
    // state is still usable for the next request.
    state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn handle_connection(
    mut stream: TcpStream,
    state: &Arc<Mutex<GpuInferenceEngine>>,
    model_name: &str,
    api_key: Option<&str>,
) -> std::io::Result<()> {
    let _latency = LatencyGuard(Instant::now());
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;

    let req = match read_request(&mut stream) {
        Ok(Some(req)) => req,
        Ok(None) => return Ok(()),
        Err(ReadError::Status(code, msg)) => return respond_error(&mut stream, code, msg),
        Err(ReadError::Io(e)) => return Err(e),
    };

    let is_health = req.method == "GET" && req.path == "/health";
    if let Some(key) = api_key {
        if !is_health && !is_authorized(&req, key) {
            metrics::record_auth_failure();
            return respond_error(&mut stream, 401, "invalid or missing API key");
        }
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => write_json(&mut stream, &json!({ "status": "ok" }), 200, false),
        ("GET", "/metrics") => write_text(&mut stream, 200, &metrics::render()),
        ("GET", "/v1/models") => respond_models(&mut stream, model_name),
        ("POST", "/v1/completions") => {
            handle_completion(&mut stream, state, model_name, &req.body, false)
        }
        ("POST", "/v1/chat/completions") => {
            handle_completion(&mut stream, state, model_name, &req.body, true)
        }
        _ => respond_error(&mut stream, 404, "not found"),
    }
}

fn handle_completion(
    stream: &mut TcpStream,
    state: &Arc<Mutex<GpuInferenceEngine>>,
    model_name: &str,
    body: &[u8],
    chat: bool,
) -> std::io::Result<()> {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(_) => return respond_error(stream, 400, "request body is not valid JSON"),
    };
    let max_tokens = req
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(32)
        .min(2048) as u32;
    let stream_resp = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let model = req
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(model_name)
        .to_string();

    let (vocab, real_tokenizer) = {
        let st = lock_engine(state);
        (st.model_info().vocab_size, st.tokenizer().cloned())
    };
    // Use the model's real GGUF tokenizer when present; otherwise fall back to
    // the placeholder WordTokenizer (e.g. for TPTF models without a tokenizer).
    let mut codec: Box<dyn TokenCodec + Send + Sync> = match real_tokenizer {
        Some(t) => Box::new(t),
        None => Box::new(WordTokenizer::new(vocab)),
    };

    // Resolve the prompt to token ids.
    let prompt_tokens: Vec<u32> = if let Some(arr) =
        req.get("prompt_tokens").and_then(|v| v.as_array())
    {
        arr.iter()
            .filter_map(|x| x.as_u64().map(|n| n as u32))
            .collect()
    } else {
        let text = if chat {
            req.get("messages")
                .and_then(|m| m.as_array())
                .map(|msgs| {
                    msgs.iter()
                        .map(|m| {
                            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                            format!("{role}: {content}\n")
                        })
                        .collect::<String>()
                })
                .unwrap_or_default()
        } else {
            match req.get("prompt") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(a)) => a
                    .iter()
                    .filter_map(|x| x.as_str())
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            }
        };
        if text.trim().is_empty() {
            vec![0]
        } else {
            codec.encode(&text)
        }
    };

    let created = now_secs();
    let id_prefix = if chat { "chatcmpl" } else { "cmpl" };
    let id = format!("{id_prefix}-{created}");

    let sampling = match parse_sampling(&req) {
        Ok(v) => v,
        Err(msg) => return respond_error(stream, 400, &msg),
    };
    let stops = match parse_stop(&req) {
        Ok(v) => v,
        Err(msg) => return respond_error(stream, 400, &msg),
    };
    // Text that could be the start of a stop sequence is held back while
    // streaming, so a stop string is never sent to the client.
    let hold = stops
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(0)
        .saturating_sub(1);

    let mut generated: Vec<u32> = Vec::new();
    let mut sent = 0usize; // bytes of decoded text already streamed
    let mut stop_hit = false;

    if stream_resp {
        write_sse_headers(stream)?;
    }

    let mut engine = lock_engine(state);
    let infer_result = engine.infer_with(&prompt_tokens, max_tokens, &sampling, |tok_id| {
        generated.push(tok_id);
        let text = codec.decode(&generated);
        let emit_to = match find_stop(&text, &stops) {
            Some(pos) => {
                stop_hit = true;
                pos
            }
            None => emit_limit(&text, sent, hold),
        };
        if stream_resp && emit_to > sent {
            let piece = &text[sent..emit_to];
            let delta = if chat {
                json!({ "role": "assistant", "content": piece })
            } else {
                json!({ "content": piece })
            };
            let chunk = stream_chunk(&id, created, &model, chat, delta, None);
            let _ = write_sse_chunk(stream, &chunk);
            sent = emit_to;
        }
        !stop_hit
    });

    if let Err(e) = infer_result {
        if stream_resp {
            let _ = write_sse_chunk(stream, &json!({ "error": e.to_string() }));
            let _ = write_sse_done(stream);
        } else {
            let err = json!({ "error": { "message": e.to_string(), "type": "runtime_error" } });
            return write_json(stream, &err, 500, false);
        }
        return Ok(());
    }

    metrics::add_generated_tokens(generated.len() as u64);
    let decoded = codec.decode(&generated);
    let text_out = match find_stop(&decoded, &stops) {
        Some(pos) => decoded[..pos].to_string(),
        None => decoded.clone(),
    };
    let finish_reason = if stop_hit { "stop" } else { "length" };

    if stream_resp {
        // Flush the held-back tail when no stop sequence ended generation.
        if !stop_hit && sent < decoded.len() {
            let piece = &decoded[sent..];
            let delta = if chat {
                json!({ "role": "assistant", "content": piece })
            } else {
                json!({ "content": piece })
            };
            let _ = write_sse_chunk(
                stream,
                &stream_chunk(&id, created, &model, chat, delta, None),
            );
        }
        let final_chunk = stream_chunk(&id, created, &model, chat, json!({}), Some(finish_reason));
        let _ = write_sse_chunk(stream, &final_chunk);
        let _ = write_sse_done(stream);
        return Ok(());
    }

    let usage = json!({
        "prompt_tokens": prompt_tokens.len(),
        "completion_tokens": generated.len(),
        "total_tokens": prompt_tokens.len() + generated.len()
    });

    let resp = if chat {
        json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": text_out },
                "finish_reason": finish_reason
            }],
            "usage": usage
        })
    } else {
        json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": text_out,
                "index": 0,
                "finish_reason": finish_reason
            }],
            "usage": usage
        })
    };

    write_json(stream, &resp, 200, false)
}

/// Build one SSE chunk for a streamed completion.
fn stream_chunk(
    id: &str,
    created: u64,
    model: &str,
    chat: bool,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    json!({
        "id": id,
        "object": if chat { "chat.completion.chunk" } else { "text_completion.chunk" },
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    })
}

/// Byte offset up to which decoded text is safe to stream: everything except
/// the last `hold` bytes, which might be the start of a stop sequence. Never
/// goes below `sent` or splits a UTF-8 character.
fn emit_limit(text: &str, sent: usize, hold: usize) -> usize {
    let mut safe = text.len().saturating_sub(hold);
    while safe > sent && !text.is_char_boundary(safe) {
        safe -= 1;
    }
    safe.max(sent)
}

/// Byte offset of the earliest stop sequence in `text`, if any.
fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter_map(|s| text.find(s.as_str())).min()
}

fn opt_f64(req: &Value, key: &str) -> Result<Option<f64>, String> {
    match req.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a number")),
    }
}

fn opt_u64(req: &Value, key: &str) -> Result<Option<u64>, String> {
    match req.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a non-negative integer")),
    }
}

/// Read and validate the sampling fields of a completion request.
pub fn parse_sampling(req: &Value) -> Result<SamplingConfig, String> {
    let temperature = opt_f64(req, "temperature")?;
    if let Some(t) = temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err("`temperature` must be between 0 and 2".into());
        }
    }
    let top_p = opt_f64(req, "top_p")?;
    if let Some(p) = top_p {
        if !(p > 0.0 && p <= 1.0) {
            return Err("`top_p` must be greater than 0 and at most 1".into());
        }
    }
    let repetition_penalty = opt_f64(req, "repetition_penalty")?;
    if let Some(r) = repetition_penalty {
        if !(r > 0.0 && r <= 10.0) {
            return Err("`repetition_penalty` must be greater than 0 and at most 10".into());
        }
    }
    let top_k = match opt_u64(req, "top_k")? {
        Some(k) => Some(u32::try_from(k).map_err(|_| "`top_k` is too large".to_string())?),
        None => None,
    };
    Ok(SamplingConfig {
        temperature: temperature.map(|t| t as f32),
        top_k,
        top_p: top_p.map(|p| p as f32),
        repetition_penalty: repetition_penalty.map(|r| r as f32),
        seed: opt_u64(req, "seed")?,
    })
}

/// Read and validate the `stop` field: a string, an array of strings, or absent.
pub fn parse_stop(req: &Value) -> Result<Vec<String>, String> {
    let stops: Vec<String> = match req.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| {
                x.as_str()
                    .map(String::from)
                    .ok_or_else(|| "`stop` entries must be strings".to_string())
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err("`stop` must be a string or an array of strings".into()),
    };
    if stops.len() > 4 {
        return Err("at most 4 stop sequences are allowed".into());
    }
    if stops.iter().any(|s| s.is_empty()) {
        return Err("stop sequences must not be empty".into());
    }
    Ok(stops)
}

fn respond_models(stream: &mut TcpStream, model_name: &str) -> std::io::Result<()> {
    let body = json!({
        "object": "list",
        "data": [{
            "id": model_name,
            "object": "model",
            "owned_by": "tpt-gpu",
            "permission": []
        }]
    });
    write_json(stream, &body, 200, false)
}

fn respond_error(stream: &mut TcpStream, status: u16, message: &str) -> std::io::Result<()> {
    let body = json!({ "error": { "message": message, "type": "invalid_request_error" } });
    write_json(stream, &body, status, false)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

fn write_json(
    stream: &mut TcpStream,
    body: &Value,
    status: u16,
    _sse: bool,
) -> std::io::Result<()> {
    metrics::record_status(status);
    let payload = serde_json::to_vec(body)?;
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status_text(status),
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()
}

fn write_text(stream: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    metrics::record_status(status);
    let header = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status_text(status),
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    metrics::record_status(200);
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_sse_chunk(stream: &mut TcpStream, chunk: &Value) -> std::io::Result<()> {
    let payload = serde_json::to_vec(chunk)?;
    stream.write_all(b"data: ")?;
    stream.write_all(&payload)?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_sse_done(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Shutdown, TcpListener};

    /// Send `raw` over a loopback connection and parse it with `read_request`.
    fn parse(raw: Vec<u8>) -> Result<Option<Request>, ReadError> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            let mut c = TcpStream::connect(addr).unwrap();
            let _ = c.write_all(&raw);
            let _ = c.shutdown(Shutdown::Write);
            // Hold the socket open briefly so the server can finish reading.
            std::thread::sleep(Duration::from_millis(200));
        });
        let (mut server_side, _) = listener.accept().unwrap();
        server_side
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let result = read_request(&mut server_side);
        client.join().unwrap();
        result
    }

    fn status_of(result: Result<Option<Request>, ReadError>) -> u16 {
        match result {
            Err(ReadError::Status(code, _)) => code,
            other => panic!("expected an HTTP error status, got {other:?}"),
        }
    }

    #[test]
    fn parses_simple_get() {
        let req = parse(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n".to_vec())
            .unwrap()
            .unwrap();
        assert_eq!(req.method, "GET");
        assert_eq!(req.path, "/health");
        assert_eq!(req.header("host"), Some("x"));
        assert!(req.body.is_empty());
    }

    #[test]
    fn parses_post_body_of_declared_length() {
        let req =
            parse(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello".to_vec())
                .unwrap()
                .unwrap();
        assert_eq!(req.body, b"hello");
    }

    #[test]
    fn oversized_header_is_rejected_with_431_not_panic() {
        // Headers that never terminate: previously this could panic in split_off.
        let mut raw = b"GET / HTTP/1.1\r\nX-Pad: ".to_vec();
        raw.extend(std::iter::repeat_n(b'a', MAX_HEADER_BYTES + 1024));
        assert_eq!(status_of(parse(raw)), 431);
    }

    #[test]
    fn oversized_content_length_is_rejected_with_413_before_reading_body() {
        let raw = format!(
            "POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        assert_eq!(status_of(parse(raw.into_bytes())), 413);
    }

    #[test]
    fn invalid_content_length_is_400() {
        assert_eq!(
            status_of(parse(
                b"POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n".to_vec()
            )),
            400
        );
    }

    #[test]
    fn chunked_encoding_is_rejected_with_501() {
        assert_eq!(
            status_of(parse(
                b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec()
            )),
            501
        );
    }

    #[test]
    fn truncated_body_is_400() {
        assert_eq!(
            status_of(parse(
                b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc".to_vec()
            )),
            400
        );
    }

    #[test]
    fn non_utf8_headers_are_400() {
        let mut raw = b"GET / HTTP/1.1\r\nX-Bad: ".to_vec();
        raw.push(0xff);
        raw.extend_from_slice(b"\r\n\r\n");
        assert_eq!(status_of(parse(raw)), 400);
    }

    #[test]
    fn empty_connection_is_none() {
        assert!(parse(Vec::new()).unwrap().is_none());
    }

    #[test]
    fn bearer_auth_accepts_only_the_exact_key() {
        let mk = |auth: &str| Request {
            method: "GET".into(),
            path: "/v1/models".into(),
            headers: vec![("authorization".into(), auth.into())],
            body: Vec::new(),
        };
        assert!(is_authorized(&mk("Bearer secret"), "secret"));
        assert!(is_authorized(&mk("bearer secret"), "secret"));
        assert!(!is_authorized(&mk("Bearer wrong"), "secret"));
        assert!(!is_authorized(&mk("Basic secret"), "secret"));
        assert!(!is_authorized(&mk(""), "secret"));
        let no_header = Request {
            method: "GET".into(),
            path: "/".into(),
            headers: Vec::new(),
            body: Vec::new(),
        };
        assert!(!is_authorized(&no_header, "secret"));
    }

    #[test]
    fn find_subslice_locates_header_terminator() {
        assert_eq!(find_subslice(b"abc\r\n\r\ndef", b"\r\n\r\n"), Some(3));
        assert_eq!(find_subslice(b"abc", b"\r\n\r\n"), None);
    }
}

#[cfg(test)]
mod sampling_tests {
    use super::*;

    #[test]
    fn absent_sampling_fields_give_defaults() {
        let cfg = parse_sampling(&json!({"prompt": "hi"})).unwrap();
        assert_eq!(cfg, SamplingConfig::default());
    }

    #[test]
    fn valid_sampling_fields_are_parsed() {
        let cfg = parse_sampling(&json!({
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "repetition_penalty": 1.1,
            "seed": 1234
        }))
        .unwrap();
        assert!((cfg.temperature.unwrap() - 0.7).abs() < 1e-6);
        assert!((cfg.top_p.unwrap() - 0.9).abs() < 1e-6);
        assert_eq!(cfg.top_k, Some(40));
        assert!((cfg.repetition_penalty.unwrap() - 1.1).abs() < 1e-6);
        assert_eq!(cfg.seed, Some(1234));
    }

    #[test]
    fn out_of_range_sampling_fields_are_rejected() {
        for body in [
            json!({"temperature": -0.1}),
            json!({"temperature": 2.5}),
            json!({"top_p": 0.0}),
            json!({"top_p": 1.5}),
            json!({"repetition_penalty": 0.0}),
            json!({"top_k": -1}),
            json!({"seed": "abc"}),
            json!({"temperature": "hot"}),
        ] {
            assert!(parse_sampling(&body).is_err(), "should reject {body}");
        }
    }

    #[test]
    fn stop_accepts_string_or_array() {
        assert_eq!(parse_stop(&json!({})).unwrap(), Vec::<String>::new());
        assert_eq!(
            parse_stop(&json!({"stop": "\n"})).unwrap(),
            vec!["\n".to_string()]
        );
        assert_eq!(
            parse_stop(&json!({"stop": ["a", "bb"]})).unwrap(),
            vec!["a".to_string(), "bb".to_string()]
        );
    }

    #[test]
    fn stop_rejects_bad_shapes() {
        assert!(parse_stop(&json!({"stop": ["a", "b", "c", "d", "e"]})).is_err());
        assert!(parse_stop(&json!({"stop": [""]})).is_err());
        assert!(parse_stop(&json!({"stop": [1]})).is_err());
        assert!(parse_stop(&json!({"stop": 3})).is_err());
    }

    #[test]
    fn find_stop_returns_earliest_match() {
        let stops = vec!["END".to_string(), "STOP".to_string()];
        assert_eq!(find_stop("abc STOP def END", &stops), Some(4));
        assert_eq!(find_stop("no match", &stops), None);
        assert_eq!(find_stop("anything", &[]), None);
    }

    #[test]
    fn emit_limit_holds_back_possible_stop_prefix() {
        // Holding 2 bytes back leaves "hel" safe to send from "hello".
        assert_eq!(emit_limit("hello", 0, 2), 3);
        // Never moves backwards past what was already sent.
        assert_eq!(emit_limit("hi", 2, 5), 2);
        // Does not split a multi-byte character ("é" is two bytes).
        assert_eq!(emit_limit("aé", 0, 2), 1);
    }
}
