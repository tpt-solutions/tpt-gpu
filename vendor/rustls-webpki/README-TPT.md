# rustls-webpki (TPT internal copy)

Vendored from rustls-webpki 0.103.16 (upstream: https://github.com/rustls/webpki,
license ISC; see LICENSE in this directory).

Change from upstream: the optional `ring` dependency, the `ring` feature, and all
ring-gated code (`ring_algs.rs`, the `ring` module, ring entries in
`ALL_VERIFICATION_ALGS`) are removed. Upstream's `alloc` feature enabled
`ring?/alloc`, which is also removed. Cargo.lock therefore no longer contains
`ring` (Apache-2.0 AND ISC), which the project's license policy forbids.

Crypto providers: use the `aws-lc-rs` feature (ISC OR Apache-2.0 choice).
Do not re-add `ring`. When upstream drops its unconditional ring edge, delete
this copy and the `[patch.crates-io]` entry in the root Cargo.toml.
