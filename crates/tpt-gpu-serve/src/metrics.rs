//! Process-wide counters exported at `GET /metrics` in Prometheus text format.
//!
//! `tpt-serve` runs one server per process, so global atomics are enough and
//! keep the request path free of extra plumbing.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

/// Status codes this server emits. Anything else is counted under `other`.
const TRACKED_STATUSES: [u16; 9] = [200, 400, 401, 404, 413, 431, 500, 501, 503];

static STATUS_COUNTS: [AtomicU64; TRACKED_STATUSES.len() + 1] =
    [const { AtomicU64::new(0) }; TRACKED_STATUSES.len() + 1];
static GENERATED_TOKENS: AtomicU64 = AtomicU64::new(0);
static AUTH_FAILURES: AtomicU64 = AtomicU64::new(0);
static LATENCY_MICROS_SUM: AtomicU64 = AtomicU64::new(0);
static LATENCY_COUNT: AtomicU64 = AtomicU64::new(0);
static ACTIVE_CONNECTIONS: AtomicUsize = AtomicUsize::new(0);

fn status_index(status: u16) -> usize {
    TRACKED_STATUSES
        .iter()
        .position(|&s| s == status)
        .unwrap_or(TRACKED_STATUSES.len())
}

/// Count a response by status code. Called once per response written.
pub fn record_status(status: u16) {
    STATUS_COUNTS[status_index(status)].fetch_add(1, Ordering::Relaxed);
}

/// Record the end-to-end handling time of one request.
pub fn record_latency(elapsed: Duration) {
    LATENCY_MICROS_SUM.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
    LATENCY_COUNT.fetch_add(1, Ordering::Relaxed);
}

pub fn add_generated_tokens(n: u64) {
    GENERATED_TOKENS.fetch_add(n, Ordering::Relaxed);
}

pub fn record_auth_failure() {
    AUTH_FAILURES.fetch_add(1, Ordering::Relaxed);
}

/// Current number of open connections.
pub fn active_connections() -> usize {
    ACTIVE_CONNECTIONS.load(Ordering::Acquire)
}

/// Reserve a connection slot. The accept loop is the only caller, so a plain
/// check-then-add cannot race.
pub fn open_connection() {
    ACTIVE_CONNECTIONS.fetch_add(1, Ordering::AcqRel);
}

pub fn close_connection() {
    ACTIVE_CONNECTIONS.fetch_sub(1, Ordering::AcqRel);
}

/// Render all metrics in Prometheus text exposition format (version 0.0.4).
pub fn render() -> String {
    let mut out = String::new();

    let _ = writeln!(
        out,
        "# HELP tpt_serve_requests_total Completed HTTP responses by status code."
    );
    let _ = writeln!(out, "# TYPE tpt_serve_requests_total counter");
    for (i, status) in TRACKED_STATUSES.iter().enumerate() {
        let _ = writeln!(
            out,
            "tpt_serve_requests_total{{status=\"{status}\"}} {}",
            STATUS_COUNTS[i].load(Ordering::Relaxed)
        );
    }
    let _ = writeln!(
        out,
        "tpt_serve_requests_total{{status=\"other\"}} {}",
        STATUS_COUNTS[TRACKED_STATUSES.len()].load(Ordering::Relaxed)
    );

    let _ = writeln!(
        out,
        "# HELP tpt_serve_generated_tokens_total Tokens generated across all requests."
    );
    let _ = writeln!(out, "# TYPE tpt_serve_generated_tokens_total counter");
    let _ = writeln!(
        out,
        "tpt_serve_generated_tokens_total {}",
        GENERATED_TOKENS.load(Ordering::Relaxed)
    );

    let _ = writeln!(
        out,
        "# HELP tpt_serve_auth_failures_total Requests rejected for a missing or wrong API key."
    );
    let _ = writeln!(out, "# TYPE tpt_serve_auth_failures_total counter");
    let _ = writeln!(
        out,
        "tpt_serve_auth_failures_total {}",
        AUTH_FAILURES.load(Ordering::Relaxed)
    );

    let _ = writeln!(
        out,
        "# HELP tpt_serve_request_duration_seconds Time spent handling each request."
    );
    let _ = writeln!(out, "# TYPE tpt_serve_request_duration_seconds summary");
    let _ = writeln!(
        out,
        "tpt_serve_request_duration_seconds_sum {}",
        LATENCY_MICROS_SUM.load(Ordering::Relaxed) as f64 / 1e6
    );
    let _ = writeln!(
        out,
        "tpt_serve_request_duration_seconds_count {}",
        LATENCY_COUNT.load(Ordering::Relaxed)
    );

    let _ = writeln!(
        out,
        "# HELP tpt_serve_active_connections Open client connections."
    );
    let _ = writeln!(out, "# TYPE tpt_serve_active_connections gauge");
    let _ = writeln!(out, "tpt_serve_active_connections {}", active_connections());

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracked_statuses_map_to_their_own_bucket() {
        assert_eq!(status_index(200), 0);
        assert_eq!(status_index(503), TRACKED_STATUSES.len() - 1);
        assert_eq!(status_index(418), TRACKED_STATUSES.len());
    }

    #[test]
    fn render_exposes_every_metric_family() {
        let text = render();
        for family in [
            "tpt_serve_requests_total{status=\"200\"}",
            "tpt_serve_requests_total{status=\"other\"}",
            "tpt_serve_generated_tokens_total",
            "tpt_serve_auth_failures_total",
            "tpt_serve_request_duration_seconds_sum",
            "tpt_serve_request_duration_seconds_count",
            "tpt_serve_active_connections",
        ] {
            assert!(text.contains(family), "missing {family} in:\n{text}");
        }
    }
}
