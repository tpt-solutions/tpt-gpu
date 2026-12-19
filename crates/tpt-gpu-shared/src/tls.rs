//! HTTP agent construction shared by the AI provider clients.
//!
//! TLS uses the pure-Rust `tpt-crypto-rustls` CryptoProvider, so no aws-lc-rs
//! or ring code (both need Apache-2.0) is in the dependency graph.
//!
//! WARNING: `tpt-crypto-rustls` is NOT AUDITED. Its README says not to use it
//! to protect real traffic until an audit is complete.

use std::sync::Arc;

/// Agent that verifies TLS with `tpt-crypto-rustls` and does not turn HTTP
/// error statuses into transport errors (callers inspect the status).
pub(crate) fn agent() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .unversioned_rustls_crypto_provider(Arc::new(tpt_crypto_rustls::provider()))
        .build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .http_status_as_error(false)
        .build()
        .new_agent()
}
