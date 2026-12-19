//! Next-token sampling from a logit vector.
//!
//! The pipeline, applied in this order:
//!
//! 1. **Repetition penalty** — each distinct token already seen (prompt or
//!    generated) has its logit divided by the penalty if positive, multiplied if
//!    negative. A penalty of `1.0` is a no-op.
//! 2. **Greedy** — if `temperature <= 0` or `top_k == 1`, return the argmax.
//! 3. **Temperature** — logits are divided by `temperature`.
//! 4. **Top-k** — keep the `top_k` highest logits (`0` disables the filter).
//! 5. **Softmax** over the kept candidates.
//! 6. **Top-p (nucleus)** — keep the smallest prefix of candidates, sorted by
//!    probability, whose cumulative probability reaches `top_p`, then
//!    renormalise.
//! 7. **Draw** one token using the xorshift64 state supplied by the caller.
//!
//! Everything here is host-side and pure, so it is testable without a model or
//! a GPU.

/// Caller-supplied sampling options. `None` means "use the model default" (the
/// arch template's temperature and top-k); see
/// [`crate::inference::GpuInferenceEngine::infer_with`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingConfig {
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    /// Re-seeds the engine's RNG for this request, so the output is
    /// reproducible for a given seed and prompt.
    pub seed: Option<u64>,
}

/// Fully-resolved sampling parameters used by [`sample_token`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedSampling {
    pub temperature: f32,
    /// `0` disables the top-k filter.
    pub top_k: usize,
    /// `1.0` disables the nucleus filter.
    pub top_p: f32,
    /// `1.0` disables the repetition penalty.
    pub repetition_penalty: f32,
}

/// Pick the next token id from `logits`.
///
/// `history` is every token the penalty should consider (prompt and generated
/// tokens). `rng` is advanced by exactly one step unless the choice is greedy.
pub fn sample_token(logits: &[f32], history: &[u32], s: &ResolvedSampling, rng: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }

    let mut l = logits.to_vec();

    if s.repetition_penalty != 1.0 {
        let mut seen: Vec<u32> = history.to_vec();
        seen.sort_unstable();
        seen.dedup();
        for &t in &seen {
            if let Some(x) = l.get_mut(t as usize) {
                if *x > 0.0 {
                    *x /= s.repetition_penalty;
                } else {
                    *x *= s.repetition_penalty;
                }
            }
        }
    }

    if s.temperature <= 0.0 || s.top_k == 1 {
        return argmax(&l);
    }

    // Temperature, then sort candidates by score (descending).
    let mut cand: Vec<(usize, f32)> = l
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / s.temperature))
        .collect();
    cand.sort_unstable_by(|(_, a), (_, b)| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));

    if s.top_k > 0 {
        cand.truncate(s.top_k.min(cand.len()).max(1));
    }

    // Numerically-stable softmax over the candidates.
    let max_val = cand
        .iter()
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = cand.iter().map(|(_, v)| (*v - max_val).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 {
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }

    // Nucleus filter: candidates are already sorted by score, which is the same
    // order as by probability because softmax is monotone.
    if s.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cum += p;
            if cum >= s.top_p {
                keep = i + 1;
                break;
            }
        }
        cand.truncate(keep);
        probs.truncate(keep);
        let kept: f32 = probs.iter().sum();
        if kept > 0.0 {
            for p in probs.iter_mut() {
                *p /= kept;
            }
        }
    }

    let u = xorshift64(rng);
    let mut cumsum = 0.0f32;
    for (i, p) in probs.iter().enumerate() {
        cumsum += p;
        if u <= cumsum || i + 1 == cand.len() {
            return cand[i].0 as u32;
        }
    }
    cand[0].0 as u32
}

/// Index of the largest value. Ties resolve to the last index, as in
/// `Iterator::max_by`.
fn argmax(xs: &[f32]) -> u32 {
    xs.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// xorshift64 step. Returns a value in `[0, 1]`. `state` must be non-zero.
fn xorshift64(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x as f64 / u64::MAX as f64) as f32
}

/// Turn a user seed into a non-zero xorshift state.
///
/// The seed is run through the splitmix64 finaliser first. A plain XOR would
/// leave nearby seeds with nearly identical xorshift output.
pub fn seed_to_state(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 {
        0x853c_49e6_748f_ea9b
    } else {
        z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(temperature: f32, top_k: usize, top_p: f32) -> ResolvedSampling {
        ResolvedSampling {
            temperature,
            top_k,
            top_p,
            repetition_penalty: 1.0,
        }
    }

    #[test]
    fn greedy_returns_argmax() {
        let mut rng = 1u64;
        let logits = [0.1, 0.5, 0.9, 0.3];
        assert_eq!(sample_token(&logits, &[], &plain(0.0, 0, 1.0), &mut rng), 2);
        assert_eq!(sample_token(&logits, &[], &plain(1.0, 1, 1.0), &mut rng), 2);
    }

    #[test]
    fn top_k_one_is_greedy_without_consuming_rng() {
        let mut rng = 0x1234u64;
        let before = rng;
        let _ = sample_token(&[0.0, 3.0, 1.0], &[], &plain(1.0, 1, 1.0), &mut rng);
        assert_eq!(rng, before);
    }

    #[test]
    fn top_p_restricts_to_nucleus() {
        // Probabilities are roughly [0.9, 0.09, 0.009, ...]. With top_p = 0.5 the
        // nucleus is only the top token, so every draw must be token 0.
        let logits = [10.0, 6.0, 4.0, 2.0];
        let s = plain(1.0, 0, 0.5);
        for seed in 1..200u64 {
            let mut rng = seed_to_state(seed);
            assert_eq!(sample_token(&logits, &[], &s, &mut rng), 0);
        }
    }

    #[test]
    fn top_p_one_keeps_full_distribution() {
        // Uniform logits: over many seeds, more than one token must appear.
        let logits = [1.0, 1.0, 1.0, 1.0];
        let s = plain(1.0, 0, 1.0);
        let mut seen = std::collections::HashSet::new();
        for seed in 1..200u64 {
            let mut rng = seed_to_state(seed);
            seen.insert(sample_token(&logits, &[], &s, &mut rng));
        }
        assert!(seen.len() > 1);
    }

    #[test]
    fn top_k_limits_candidates() {
        let logits = [0.0, 5.0, 4.0, -3.0, -4.0];
        let s = plain(1.0, 2, 1.0);
        for seed in 1..200u64 {
            let mut rng = seed_to_state(seed);
            let t = sample_token(&logits, &[], &s, &mut rng);
            assert!(t == 1 || t == 2, "token {t} outside top-2");
        }
    }

    #[test]
    fn same_seed_gives_same_token() {
        let logits = [0.3, 0.2, 0.5, 0.1, 0.4];
        let s = plain(1.0, 0, 0.9);
        let mut a = seed_to_state(42);
        let mut b = seed_to_state(42);
        for _ in 0..20 {
            assert_eq!(
                sample_token(&logits, &[], &s, &mut a),
                sample_token(&logits, &[], &s, &mut b)
            );
        }
    }

    #[test]
    fn repetition_penalty_demotes_seen_tokens() {
        // Token 0 is the greedy winner; a penalty on it must hand the win to token 1.
        let logits = [2.0, 1.9];
        let s = ResolvedSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.5,
        };
        let mut rng = 1u64;
        assert_eq!(sample_token(&logits, &[], &s, &mut rng), 0);
        assert_eq!(sample_token(&logits, &[0, 0, 0], &s, &mut rng), 1);
    }

    #[test]
    fn repetition_penalty_on_negative_logit_pushes_further_down() {
        let logits = [-1.0, -1.1];
        let s = ResolvedSampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 2.0,
        };
        let mut rng = 1u64;
        // Token 0 at -1.0 is penalised to -2.0, so token 1 at -1.1 wins.
        assert_eq!(sample_token(&logits, &[0], &s, &mut rng), 1);
    }

    #[test]
    fn seed_to_state_is_never_zero() {
        let s = seed_to_state(0x9E37_79B9_7F4A_7C15);
        assert_ne!(s, 0);
    }
}
