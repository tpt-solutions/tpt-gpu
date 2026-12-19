//! Reference CPU GEMM used by `--cpu` timing mode.
//!
//! This is a plain f32 triple loop, not a tuned BLAS. Its time is a real
//! measurement of this host running naive code. It is NOT a GPU result and is
//! tagged `cpu-measured` in reports, so the scoreboard never ranks it.

use std::hint::black_box;
use std::time::Instant;

/// `c = a (m×k) · b (k×n)`, row-major f32. `c` is overwritten.
pub fn gemm_f32(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    c.iter_mut().for_each(|x| *x = 0.0);
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            let row_b = &b[p * n..p * n + n];
            let row_c = &mut c[i * n..i * n + n];
            for (cij, bpj) in row_c.iter_mut().zip(row_b) {
                *cij += aip * bpj;
            }
        }
    }
}

/// Median wall-clock time, in milliseconds, of `iters` timed runs after `warmup`
/// untimed runs.
pub fn time_gemm_ms(m: usize, k: usize, n: usize, warmup: u32, iters: u32) -> f64 {
    let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 * 0.5).collect();
    let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 0.25).collect();
    let mut c = vec![0.0f32; m * n];

    for _ in 0..warmup {
        gemm_f32(black_box(&a), black_box(&b), &mut c, m, k, n);
        black_box(&c);
    }

    let mut samples: Vec<f64> = Vec::with_capacity(iters.max(1) as usize);
    for _ in 0..iters.max(1) {
        let start = Instant::now();
        gemm_f32(black_box(&a), black_box(&b), &mut c, m, k, n);
        black_box(&c);
        samples.push(start.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    samples[samples.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_times_matrix_returns_matrix() {
        // A = I(2), B = [[1,2],[3,4]] → C = B
        let a = [1.0, 0.0, 0.0, 1.0];
        let b = [1.0, 2.0, 3.0, 4.0];
        let mut c = [0.0; 4];
        gemm_f32(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, b);
    }

    #[test]
    fn timing_returns_positive_median() {
        let ms = time_gemm_ms(16, 16, 16, 1, 3);
        assert!(ms >= 0.0);
    }
}
