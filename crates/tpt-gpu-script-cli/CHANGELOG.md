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

### Changed

- Reworked the CLI into a library (`src/lib.rs`) plus a thin `tpt` binary, so subcommands are unit-testable.
- `tpt` is the canonical binary name. `cargo install tpt-gpu-script-cli` installs both `tpt` and `tpt-gpu-script`.

- The dispatcher exposes `tpt inspect` and `tpt doctor` subcommands alongside `check`, `compile`, `run`, `ops`, `modules`, `docs`, `compat`, `new`, and `init`.

## [0.1.0]

### Added

- Initial release: The 	pt CLI (also 	pt-gpu-script): lex → parse → type-check → codegen for .tpts sources, plus uild/check/mt.
- Published as part of the TPT GPU `0.1.0` workspace release.

---

*For workspace-wide changes, see the [root CHANGELOG](../../CHANGELOG.md).*
