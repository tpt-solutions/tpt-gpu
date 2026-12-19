//! `tpt run hf:<owner>/<repo>/<file>.gguf` — download a model and serve it.
//!
//! Steps: parse the spec, download into the shared registry (`~/.tpt/models/`)
//! unless it is already registered, then start the sibling `tpt-serve` binary on
//! that model. Spec parsing and flag handling are pure functions so they can be
//! tested without the network.

use std::path::{Path, PathBuf};
use std::process::Command;

use tpt_gpu_model_registry::hf::{self, HfDownload};
use tpt_gpu_model_registry::ModelRegistry;

/// A parsed `hf:` spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfSpec {
    /// Direct download URL on huggingface.co.
    pub url: String,
    /// Registry name derived from the file name.
    pub default_name: String,
}

/// Options after the spec on the command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunFlags {
    pub port: u16,
    pub host: String,
    pub name: Option<String>,
    pub arch: String,
    pub sha256: Option<String>,
}

impl Default for RunFlags {
    fn default() -> Self {
        RunFlags {
            port: 8080,
            host: "127.0.0.1".into(),
            name: None,
            arch: "auto".into(),
            sha256: None,
        }
    }
}

/// Parse `hf:<owner>/<repo>/<path/to/file.gguf>`.
pub fn parse_hf_spec(spec: &str) -> Result<HfSpec, String> {
    let body = spec
        .strip_prefix("hf:")
        .ok_or_else(|| format!("expected `hf:<owner>/<repo>/<file.gguf>`, got `{spec}`"))?;
    let parts: Vec<&str> = body.split('/').collect();
    if parts.len() < 3 || parts.iter().any(|p| p.is_empty()) {
        return Err(format!(
            "expected `hf:<owner>/<repo>/<file.gguf>`, got `{spec}`"
        ));
    }
    let (owner, repo) = (parts[0], parts[1]);
    let file_path = parts[2..].join("/");
    if !file_path.to_ascii_lowercase().ends_with(".gguf") {
        return Err(format!("only GGUF files are supported, got `{file_path}`"));
    }
    let file_name = parts[parts.len() - 1];
    let stem = file_name.trim_end_matches(".gguf");
    let default_name: String = stem
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    Ok(HfSpec {
        url: format!("https://huggingface.co/{owner}/{repo}/resolve/main/{file_path}"),
        default_name,
    })
}

/// Parse the flags that follow the spec.
pub fn parse_flags(args: &[String]) -> Result<RunFlags, String> {
    let mut flags = RunFlags::default();
    let mut i = 0;
    while i < args.len() {
        let value = |i: usize| {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("`{}` needs a value", args[i]))
        };
        match args[i].as_str() {
            "--port" => {
                let v = value(i)?;
                flags.port = v.parse().map_err(|_| format!("invalid port `{v}`"))?;
                i += 2;
            }
            "--host" => {
                flags.host = value(i)?;
                i += 2;
            }
            "--name" => {
                flags.name = Some(value(i)?);
                i += 2;
            }
            "--arch" => {
                flags.arch = value(i)?;
                i += 2;
            }
            "--sha256" => {
                flags.sha256 = Some(value(i)?.to_ascii_lowercase());
                i += 2;
            }
            other => return Err(format!("unknown option `{other}`")),
        }
    }
    Ok(flags)
}

/// Locate `tpt-serve` next to this executable, then fall back to PATH.
fn serve_binary() -> PathBuf {
    let name = if cfg!(windows) {
        "tpt-serve.exe"
    } else {
        "tpt-serve"
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(name);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    PathBuf::from(name)
}

/// Entry point for `tpt run hf:...`. Returns the process exit code.
pub fn cmd_run_model(spec: &str, rest: &[String]) -> i32 {
    let parsed = match parse_hf_spec(spec) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("tpt run: {e}");
            return 2;
        }
    };
    let flags = match parse_flags(rest) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("tpt run: {e}");
            return 2;
        }
    };
    let name = flags.name.clone().unwrap_or(parsed.default_name.clone());

    let mut registry = match ModelRegistry::open() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("tpt run: cannot open model registry: {e:#}");
            return 1;
        }
    };

    let model_path: PathBuf = match registry.find_by_name(&name).cloned() {
        Some(entry) => {
            if entry.source.as_deref() != Some(parsed.url.as_str()) {
                eprintln!(
                    "tpt run: `{name}` is already registered from a different source. \
                     Pass --name <other> to register this one."
                );
                return 2;
            }
            println!("tpt run: `{name}` already in the registry, skipping download");
            registry.model_path(&entry)
        }
        None => {
            println!("tpt run: downloading {}", parsed.url);
            let download = HfDownload {
                url: parsed.url.clone(),
                name: name.clone(),
                arch: flags.arch.clone(),
                size_gb: 0.0,
                expected_sha256: flags.sha256.clone(),
            };
            match hf::download(&mut registry, download) {
                Ok(path) => path,
                Err(e) => {
                    eprintln!("tpt run: download failed: {e:#}");
                    return 1;
                }
            }
        }
    };

    serve(&model_path, &flags)
}

fn serve(model_path: &Path, flags: &RunFlags) -> i32 {
    println!(
        "tpt run: serving {} on http://{}:{}",
        model_path.display(),
        flags.host,
        flags.port
    );
    let status = Command::new(serve_binary())
        .arg("--model")
        .arg(model_path)
        .arg("--host")
        .arg(&flags.host)
        .arg("--port")
        .arg(flags.port.to_string())
        .status();
    match status {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!(
                "tpt run: could not start tpt-serve ({e}). Build it with \
                 `cargo build -p tpt-gpu-serve` and keep it next to `tpt`, or put it on PATH."
            );
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_repo_and_file_into_resolve_url() {
        let spec = parse_hf_spec("hf:TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_K_M.gguf").unwrap();
        assert_eq!(
            spec.url,
            "https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_K_M.gguf"
        );
        assert_eq!(spec.default_name, "llama-2-7b.q4_k_m");
    }

    #[test]
    fn supports_nested_file_paths() {
        let spec = parse_hf_spec("hf:owner/repo/quant/model.gguf").unwrap();
        assert!(spec.url.ends_with("/resolve/main/quant/model.gguf"));
    }

    #[test]
    fn rejects_malformed_specs() {
        assert!(parse_hf_spec("owner/repo/file.gguf").is_err());
        assert!(parse_hf_spec("hf:owner/repo").is_err());
        assert!(parse_hf_spec("hf://repo/file.gguf").is_err());
        assert!(parse_hf_spec("hf:owner/repo/weights.safetensors").is_err());
    }

    #[test]
    fn flags_default_and_override() {
        assert_eq!(parse_flags(&[]).unwrap(), RunFlags::default());
        let args: Vec<String> = ["--port", "9000", "--name", "m1", "--sha256", "ABCD"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let f = parse_flags(&args).unwrap();
        assert_eq!(f.port, 9000);
        assert_eq!(f.name.as_deref(), Some("m1"));
        assert_eq!(f.sha256.as_deref(), Some("abcd"));
    }

    #[test]
    fn flags_reject_unknown_and_bad_values() {
        let bad_port: Vec<String> = ["--port", "eighty"].iter().map(|s| s.to_string()).collect();
        assert!(parse_flags(&bad_port).is_err());
        let unknown: Vec<String> = ["--gpus", "2"].iter().map(|s| s.to_string()).collect();
        assert!(parse_flags(&unknown).is_err());
        let missing: Vec<String> = ["--port"].iter().map(|s| s.to_string()).collect();
        assert!(parse_flags(&missing).is_err());
    }
}
