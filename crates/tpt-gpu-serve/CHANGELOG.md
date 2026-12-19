# Changelog

All notable changes to this crate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Versioning note.** This crate is published to
> [crates.io](https://crates.io) as part of the TPT GPU workspace at `0.1.0`.
> `0.1.x` is pre-1.0, so the public API is **not yet guaranteed stable** and may
> change in a `0.2.0` release.

---
## [Unreleased]

Pending changes for the next crate release after `0.1.0`.

### Added

- Initial release (not part of the `0.1.0` crates.io publish): `tpt-serve`, an OpenAI-compatible HTTP server built on `std::net::TcpListener` for GGUF/TPTF LLM inference, with non-streaming and SSE streaming.
- `GET /v1/models`, `POST /v1/completions`, and `POST /v1/chat/completions`.
- Uses the GGUF tokenizer from `tpt-gpu-runtime` when present, so responses contain real model text.

---

*For workspace-wide changes, see the [root CHANGELOG](../../CHANGELOG.md).*
