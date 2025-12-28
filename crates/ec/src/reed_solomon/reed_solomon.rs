use alloc::vec::Vec;
use core::marker::PhantomData;
use core::fmt;

use lambdaworks_math::field::traits::{FieldWithCardinality, IsField};
use lambdaworks_math::polynomial::Polynomial;

use crate::reed_solomon::traits::{hamming_distance, relative_hamming_distance, DecodeError, IsLinearCode, IsMDSCode, FE};
use crate::utils::{index_to_coords_dynamic};

/// Reed–Solomon specific error type.
///
/// This is intended for parameter validation and safe encode entry points.
/// The `IsLinearCode` trait itself still exposes a panic-on-bug `encode()`,
/// mirroring the style used in many lambdaworks modules (traits keep a
/// simple signature; checked wrappers live on the concrete type).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReedSolomonError {
    /// Invalid (n, k) parameters or empty evaluation set.
    InvalidParameters { n: usize, k: usize },

    /// Evaluation points are not pairwise distinct.
    DuplicateEvaluationPoints,

    /// Message length does not match k.
    MessageLengthMismatch { expected: usize, got: usize },

    /// Not a list decodable code.
    NotListDecodable,

    /// The full codebook F^k is too large to enumerate.
    CodebookTooLarge {
        q: u64,
        k: usize,
        max_supported: u64,
    },
}

/// A tiny deterministic xorshift64 PRNG (no external deps).
#[inline]
fn xorshift64(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

/// Given a w ∈ Fⁿ and δ, returns a list of codewords whose relative distance is less than δ
pub trait IsListDecodable<F>: IsLinearCode<F>
where
    F: IsField + FieldWithCardinality
{
    fn list_decoder(&self, w: &[FE<F>], delta: f64) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError> ;

    fn codewords (&self) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError>;

    fn check_codebook_size(&self, q: u64) -> Result<u64, ReedSolomonError>;

    /// is_delta_close fallback to this (for large field)
    fn is_delta_close_via_interpolation(&self, w: &[FE<F>], delta: f64) -> Result<bool, ReedSolomonError>;

    fn is_delta_close(&self, w: &[FE<F>], delta: f64) -> Result<bool, ReedSolomonError>;
    fn is_delta_far(&self, w: &[FE<F>], delta: f64) -> Result<bool, ReedSolomonError>;

    /// Find `count` many words in F^n that are δ-close to this code.
    ///
    /// This is useful for experiments (e.g., proximity-gap demos).
    fn find_delta_close_words(
        &self,
        delta: f64,
        count: usize,
    ) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError>;


    /// Find `count` many words in F^n that are δ-far from this code.
    ///
    /// This is useful for experiments (e.g., proximity-gap demos).
    /// For large fields, use RandomSampling; for tiny fields, DfsEnumerate is deterministic.
    fn find_delta_far_words(
        &self,
        delta: f64,
        count: usize,
        mode: SearchMode,
    ) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError> {
        let n = self.length();
        if count == 0 {
            return Ok(Vec::new());
        }

        if !delta.is_finite() || delta < 0.0 || delta > 1.0 {
            return Err(ReedSolomonError::NotListDecodable);
        }

        let mut found: Vec<Vec<FE<F>>> = Vec::with_capacity(count);

        // push if δ-far and unique
        let mut try_push = |found: &mut Vec<Vec<FE<F>>>, w: Vec<FE<F>>| -> Result<(), ReedSolomonError> {
            if self.is_delta_far(&w, delta)? && !found.iter().any(|x| x == &w) {
                found.push(w);
            }
            Ok(())
        };

        match mode {
            SearchMode::RandomSampling { seed, max_trials } => {
                let q = F::cardinality();
                if q == 0 {
                    return Err(ReedSolomonError::NotListDecodable);
                }

                let mut state = seed;
                for _ in 0..max_trials {
                    if found.len() >= count {
                        break;
                    }

                    let mut w = Vec::with_capacity(n);
                    for _ in 0..n {
                        state = xorshift64(state);
                        let x = state % q;
                        w.push(FE::<F>::from(x));
                    }
                    try_push(&mut found, w)?;
                }
            }

            SearchMode::DfsEnumerate { max_nodes } => {
                let q = F::cardinality();
                if q == 0 {
                    return Err(ReedSolomonError::NotListDecodable);
                }

                // DFS as a base-q counter with an explicit node budget.
                let mut digits = vec![0u64; n];
                let mut visited = 0u64;

                loop {
                    if visited >= max_nodes || found.len() >= count {
                        break;
                    }
                    visited += 1;

                    let w = digits.iter().copied().map(FE::<F>::from).collect::<Vec<_>>();
                    try_push(&mut found, w)?;

                    // increment digits (base q)
                    let mut pos = 0usize;
                    loop {
                        if pos == n {
                            // exhausted
                            visited = max_nodes;
                            break;
                        }
                        digits[pos] += 1;
                        if digits[pos] < q {
                            break;
                        }
                        digits[pos] = 0;
                        pos += 1;
                    }
                }
            }
        }

        if found.len() < count {
            // For tests/experiments, failing fast is better than returning a short list silently.
            return Err(ReedSolomonError::NotListDecodable);
        }

        Ok(found)
    }
}

/// Reed–Solomon code over field F.
///
/// Parameters:
///   - n: code length
///   - k: message length
///   - eval_points: n distinct points α_0,...,α_{n-1} in F
///
/// Encoding:
///   Given message m = (m_0,...,m_{k-1}) ∈ F^k, interpret it as a polynomial
///   P(x) = m_0 + m_1 x + ... + m_{k-1} x^{k-1}.
///   The codeword is c_i = P(α_i) for i = 0..n-1.
pub struct ReedSolomonCode<F: IsField> {
    n: usize,
    k: usize,
    eval_domain: Vec<FE<F>>,  //a.k.a L
    _field: PhantomData<F>,
}

impl<F: IsField> ReedSolomonCode<F> {
    /// Checked constructor.
    ///
    /// Returns a `Result` instead of panicking, so it can be safely used
    /// from higher-level applications. For internal / test code you can
    /// still define a small `new_unchecked` wrapper if desired.
    pub fn try_new(
        eval_points: Vec<FE<F>>,
        k: usize,
    ) -> Result<Self, ReedSolomonError> {
        let n = eval_points.len();
        if n == 0 || k == 0 || k > n {
            return Err(ReedSolomonError::InvalidParameters { n, k });
        }

        // Check distinctness of evaluation points.
        for i in 0..n {
            for j in (i + 1)..n {
                if eval_points[i] == eval_points[j] {
                    return Err(ReedSolomonError::DuplicateEvaluationPoints);
                }
            }
        }

        Ok(Self {
            n,
            k,
            eval_domain: eval_points,
            _field: PhantomData,
        })
    }

    /// Convenience constructor that panics on invalid parameters.
    ///
    /// This mirrors the style of many lambdaworks math APIs: keep the
    /// signature simple, use a checked version (`try_new`) for fallible
    /// construction when integrating into larger systems.
    pub fn new(eval_points: Vec<FE<F>>, k: usize) -> Self {
        Self::try_new(eval_points, k).expect("invalid Reed–Solomon parameters")
    }

    /// Safe encoding entry point that returns a `Result`.
    ///
    /// This is the method higher-level code should prefer. The trait
    /// implementation of `encode()` simply calls this and uses a
    /// `debug_assert!` plus `unwrap()` for performance / simplicity.
    pub fn try_encode(
        &self,
        message: &[FE<F>],
    ) -> Result<Vec<FE<F>>, ReedSolomonError> {
        if message.len() != self.k {
            return Err(ReedSolomonError::MessageLengthMismatch {
                expected: self.k,
                got: message.len(),
            });
        }

        Ok(evaluate_polynomial_on_points(message, &self.eval_domain))
    }

    /// Internal helper used by `decode()` in the future to access the
    /// evaluation points if needed.
    pub fn evaluation_points(&self) -> &[FE<F>] {
        &self.eval_domain
    }

    /// Erasure-only decoder for Reed–Solomon codes.
    ///
    /// This method accepts a received word where erasures are marked with `None`.
    /// It can correct up to `n - k` erasures.
    ///
    /// # Algorithm
    /// 1. Collect all non-erased (evaluation_point, value) pairs
    /// 2. Check that at least k symbols are non-erased
    /// 3. Interpolate polynomial P(x) through the non-erased points
    /// 4. Extract the first k coefficients as the message
    ///
    /// # Returns
    /// - `Ok(message)` if decoding succeeds
    /// - `Err(DecodeError::InvalidWordLength)` if received length ≠ n
    /// - `Err(DecodeError::TooManyErrors)` if more than n-k erasures
    /// - `Err(DecodeError::DecodingFailure)` if interpolation fails
    pub fn decode_with_erasures(
        &self,
        received: &[Option<FE<F>>],
    ) -> Result<Vec<FE<F>>, DecodeError> {
        // Validate received word length
        if received.len() != self.n {
            return Err(DecodeError::InvalidWordLength {
                expected: self.n,
                got: received.len(),
            });
        }

        // Collect non-erased (evaluation_point, value) pairs
        let mut non_erased_points = Vec::new();
        let mut non_erased_values = Vec::new();

        for (i, symbol_opt) in received.iter().enumerate() {
            if let Some(symbol) = symbol_opt {
                non_erased_points.push(self.eval_domain[i].clone());
                non_erased_values.push(symbol.clone());
            }
        }

        // Check if we have enough symbols to decode
        // Need at least k non-erased symbols to uniquely determine a degree k-1 polynomial
        let num_non_erased = non_erased_points.len();
        if num_non_erased < self.k {
            return Err(DecodeError::TooManyErrors);
        }

        // Interpolate polynomial through non-erased points
        let polynomial = Polynomial::interpolate(&non_erased_points, &non_erased_values)
            .map_err(|_| DecodeError::DecodingFailure)?;

        // Extract message from polynomial coefficients
        let coeffs = polynomial.coefficients();

        // Handle case where polynomial degree < k-1 (some leading coefficients are zero)
        let mut message = Vec::with_capacity(self.k);
        for i in 0..self.k {
            if i < coeffs.len() {
                message.push(coeffs[i].clone());
            } else {
                // Polynomial degree is less than k-1, pad with zeros
                message.push(FE::<F>::zero());
            }
        }

        Ok(message)
    }
}

/// Search strategy for finding δ-far words.
/// - RandomSampling: suitable for large fields.
/// - DfsEnumerate: only for tiny fields (e.g. F5/F7/F17), bounded by max_nodes.
#[derive(Clone, Copy, Debug)]
pub enum SearchMode {
    RandomSampling { seed: u64, max_trials: u64 },
    DfsEnumerate { max_nodes: u64 },
}


impl<F> IsListDecodable<F> for ReedSolomonCode<F>
where
    F: IsField + FieldWithCardinality
{

    /// Brutal force check on all codewords
    fn list_decoder(&self, w: &[FE<F>], delta: f64) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError> {
        // Validate received word length
        if w.len() != self.n {
            return Err(ReedSolomonError::InvalidParameters {
                n: self.n,
                k: self.k,
            });
        }

        if delta < 0.0 || delta > 1.0 {
            return Err(ReedSolomonError::NotListDecodable);
        }

        let codewords = self.codewords()?;

        let result: Vec<Vec<FE<F>>> = codewords
            .into_iter()
            .filter(|cw| {
                let dist = relative_hamming_distance(cw, w);
                dist <= delta
            })
            .collect();

        Ok(result)
    }

    /// List all codewords
    fn codewords (&self) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError> {
        let q = F::cardinality();
        let codebook_size = self.check_codebook_size(q)?;  // qᵏ

        let mut result: Vec<Vec<FE<F>>> = Vec::new();
        for idx in 0u64..codebook_size {
            let msg = index_to_coords_dynamic(idx, q, self.k)
                .iter()
                .map(|x| FE::<F>::from(*x))
                .collect::<Vec<FE<F>>>();

            let cw = self.encode(&msg);
            result.push(cw);
        }

        Ok(result)
    }

    /// Check and return the size of codebook: qᵏ
    fn check_codebook_size(&self, q: u64) -> Result<u64, ReedSolomonError> {
        // up to 1<<20 in codebook size
        const MAX_CODEWORDS: u64 = 1 << 20;
        let k = self.k;

        let total = match q.checked_pow(k as u32) {
            Some(val) => val,
            None => {
                return Err(ReedSolomonError::CodebookTooLarge {
                    q,
                    k: self.k,
                    max_supported: MAX_CODEWORDS,
                });
            }
        };

        if total > MAX_CODEWORDS {
            return Err(ReedSolomonError::CodebookTooLarge {
                q,
                k: self.k,
                max_supported: MAX_CODEWORDS,
            });
        }

        Ok(total)
    }

    fn is_delta_close_via_interpolation(
        &self,
        w: &[FE<F>],
        delta: f64,
    ) -> Result<bool, ReedSolomonError> {
        // Validate length
        if w.len() != self.n {
            return Err(ReedSolomonError::InvalidParameters { n: self.n, k: self.k });
        }
        // Validate delta
        if !delta.is_finite() || delta < 0.0 || delta > 1.0 {
            return Err(ReedSolomonError::NotListDecodable);
        }

        let n = self.n;
        let k = self.k;

        // Need at least k points to interpolate a degree<k polynomial.
        if k == 0 || k > n {
            return Err(ReedSolomonError::InvalidParameters { n, k });
        }

        // max mismatches allowed
        let max_err = ((delta * n as f64) + 1e-12).floor() as usize;
        let min_agree = n - max_err;

        // If min_agree < k, interpolation-based check is still valid but becomes weak;
        // We keep it anyway.
        // Enumerate all k-subsets of indices [0..n)
        let mut idxs: Vec<usize> = (0..k).collect();

        loop {
            // Build interpolation set
            let mut xs = Vec::with_capacity(k);
            let mut ys = Vec::with_capacity(k);
            for &i in idxs.iter() {
                xs.push(self.eval_domain[i].clone());
                ys.push(w[i].clone());
            }

            // Interpolate polynomial through (xs, ys)
            // If interpolation fails (shouldn't in a field with distinct xs), skip.
            if let Ok(poly) = Polynomial::interpolate(&xs, &ys) {
                // Evaluate on all domain points and count matches
                let mut agree = 0usize;
                for (i, alpha) in self.eval_domain.iter().enumerate() {
                    if poly.evaluate(alpha) == w[i] {
                        agree += 1;
                    }
                }
                if agree >= min_agree {
                    return Ok(true);
                }
            }

            // next combination (lexicographic)
            // standard k-combination increment
            let mut pos = k;
            while pos > 0 {
                pos -= 1;
                if idxs[pos] != pos + (n - k) {
                    break;
                }
            }
            if idxs[0] == n - k && pos == 0 && idxs[pos] == pos + (n - k) {
                break;
            }
            idxs[pos] += 1;
            for j in (pos + 1)..k {
                idxs[j] = idxs[j - 1] + 1;
            }

            // termination check
            if idxs[0] > n - k {
                break;
            }
        }

        Ok(false)
    }

    /// δ-close
    /// Decide if w ∈ Fⁿ is δ-close to codewords C:
    ///     ∃ c ∈ C, s.t. Δ(c, w) ≤ δ, then w is δ-close to C
    fn is_delta_close(&self, w: &[FE<F>], delta: f64) -> Result<bool, ReedSolomonError> {
        // Validate received word length
        if w.len() != self.n {
            return Err(ReedSolomonError::InvalidParameters {
                n: self.n,
                k: self.k,
            });
        }
        // Validate delta
        if !delta.is_finite() || delta < 0.0 || delta > 1.0 {
            return Err(ReedSolomonError::NotListDecodable);
        }

        let q = F::cardinality();
        // If codebook too large, fallback to interpolation-based proximity test.
        if !self.check_codebook_size(q).is_ok() {
            return self.is_delta_close_via_interpolation(w, delta);
        }

        // ---- Full enumeration version (small field) ----
        let total = self.check_codebook_size(q)?;
        let max_err = ((delta * self.n as f64) + 1e-12).floor() as usize;

        for idx in 0..total {
            let message: Vec<FE<F>> = index_to_coords_dynamic(idx, q, self.k)
                .iter()
                .map(|x| FE::<F>::from(*x))
                .collect();

            let mut mismatches = 0usize;
            for (i, alpha) in self.eval_domain.iter().enumerate() {
                let mut acc = FE::<F>::zero();
                for c in message.iter().rev() {
                    acc = acc * alpha + c;
                }
                if acc != w[i] {
                    mismatches += 1;
                    if mismatches > max_err {
                        break;
                    }
                }
            }
            if mismatches <= max_err {
                return Ok(true);
            }
        }

        Ok(false)
    }

    /// δ-far
    /// Decide if w ∈ Fⁿ is δ-far from codewords C:
    ///     ∀ c ∈ C, Δ(c, w) > δ, then w is δ-far from C
    fn is_delta_far(
        &self,
        w: &[FE<F>],
        delta: f64,
    ) -> Result<bool, ReedSolomonError> {
        Ok(!self.is_delta_close(w, delta)?)
    }

    fn find_delta_close_words(
        &self,
        delta: f64,
        count: usize,
    ) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError> {
        if count == 0 {
            return Ok(Vec::new());
        }

        if !delta.is_finite() || delta < 0.0 || delta > 1.0 {
            return Err(ReedSolomonError::NotListDecodable);
        }

        let q = F::cardinality();
        if q == 0 {
            return Err(ReedSolomonError::NotListDecodable);
        }

        // t = floor(delta * n): positions that need to be changed
        let t = ((delta * self.n as f64) + 1e-12).floor() as usize;

        //init state, updated when a word is successfully generated
        let mut state: u64 = 0xD1CE_F00Du64;

        let mut out: Vec<Vec<FE<F>>> = Vec::with_capacity(count);

        // Prevent freezing in extreme scenario
        let max_trials: usize = count.saturating_mul(10_000).max(10_000);
        let mut trials: usize = 0;

        while out.len() < count && trials < max_trials {
            trials += 1;

            // 1) random message ∈ F^k（sample k directly to avoid computing q^k）
            let mut msg: Vec<FE<F>> = Vec::with_capacity(self.k);
            for _ in 0..self.k {
                state = xorshift64(state);
                let v = state % q;
                msg.push(FE::<F>::from(v));
            }

            // 2) encode into a codeword（0-close）
            let mut w = self.encode(&msg);

            // 3) flip over t positions => accurately control Δ(w, C) ≤ delta
            if t > 0 {
                use std::collections::HashSet;
                let mut used: HashSet<usize> = HashSet::with_capacity(t);

                while used.len() < t {
                    state = xorshift64(state);
                    let pos = (state as usize) % self.n;
                    if used.insert(pos) {
                        w[pos] = w[pos].clone() + FE::<F>::one();
                    }
                }
            }

            // 4) ensure δ-close
            if self.is_delta_close(&w, delta)? {
                out.push(w);
            }
        }

        if out.len() < count {
            // should never happen, but just in case...
            return Err(ReedSolomonError::NotListDecodable);
        }

        Ok(out)
    }

}

/// Naive polynomial evaluation backend: Horner's method on each point.
///
/// This function is intentionally free-standing so that later you can
/// introduce alternative backends (FFT/NTT, GPU kernels, batched matrix
/// multiplication, etc.) behind the same signature:
///
/// ```text
/// fn evaluate_polynomial_on_points<F: IsField>(
///     coeffs: &[FE<F>],
///     points: &[FE<F>],
/// ) -> Vec<FE<F>>
/// ```
///
/// Call sites inside `ReedSolomonCode` do not need to change when you
/// swap the implementation.
pub fn evaluate_polynomial_on_points<F: IsField>(
    coeffs: &[FE<F>],
    points: &[FE<F>],
) -> Vec<FE<F>> {
    points
        .iter()
        .map(|alpha| {
            // Horner: (((c_{k-1} * x + c_{k-2}) * x + ...) * x + c_0)
            let mut acc = FE::<F>::zero();
            for c in coeffs.iter().rev() {
                acc = acc * alpha + c;
            }
            acc
        })
        .collect()
}

impl<F: IsField> IsLinearCode<F> for ReedSolomonCode<F> {
    fn length(&self) -> usize {
        self.n
    }

    fn dimension(&self) -> usize {
        self.k
    }

    fn minimal_distance(&self) -> usize {
        // Reed–Solomon codes are MDS: d = n - k + 1.
        self.n - self.k + 1
    }

    fn encode(&self, message: &[FE<F>]) -> Vec<FE<F>> {
        // Trait-level contract: callers should pass exactly k symbols.
        // We enforce this with a debug assertion and delegate to the
        // checked `try_encode` implementation.
        debug_assert_eq!(
            message.len(),
            self.k,
            "ReedSolomonCode::encode expects message length = k"
        );
        self.try_encode(message).expect("message length mismatch")
    }

    fn decode(&self, received: &[FE<F>]) -> Result<Vec<FE<F>>, DecodeError> {
        // Basic Reed–Solomon decoder for the coefficient-based encoding.
        //
        // This implementation assumes all n symbols are received correctly.
        // For erasure decoding (where some positions are unknown), see the
        // separate `decode_with_erasures` method which accepts Option types.

        // Validate received word length
        if received.len() != self.n {
            return Err(DecodeError::InvalidWordLength {
                expected: self.n,
                got: received.len(),
            });
        }

        // Interpolate the polynomial P(x) through the received points.
        // For coefficient-based RS: message = [m₀, m₁, ..., m_{k-1}]
        // encoded as P(x) = m₀ + m₁x + ... + m_{k-1}x^{k-1}
        // and codeword = [P(α₀), P(α₁), ..., P(α_{n-1})].
        //
        // To decode: interpolate through (αᵢ, received[i]) for all i,
        // then extract the first k coefficients.
        let polynomial = Polynomial::interpolate(&self.eval_domain, received)
            .map_err(|_| DecodeError::DecodingFailure)?;

        // Extract message from polynomial coefficients
        let coeffs = polynomial.coefficients();

        // Handle case where polynomial degree < k-1 (some leading coefficients are zero)
        let mut message = Vec::with_capacity(self.k);
        for i in 0..self.k {
            if i < coeffs.len() {
                message.push(coeffs[i].clone());
            } else {
                // Polynomial degree is less than k-1, pad with zeros
                message.push(FE::<F>::zero());
            }
        }

        Ok(message)
    }
}

impl<F: IsField> IsMDSCode<F> for ReedSolomonCode<F> {
    // All distance-related helpers (is_mds, relative_min_distance, etc.)
    // come from the default trait implementation.
}

impl<F> fmt::Display for ReedSolomonCode<F>
where
    F: IsField,
    F::BaseType: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.length();
        let k = self.dimension();
        let d_min = self.minimal_distance();

        //RS<n,k,d_min> over F
        write!(f, "RS<{}, {}, {}> over GF", n, k, d_min)?;

        //evaluation domain {{
        write!(f, ", over eval domain = GF{{")?;

        let points = self.evaluation_points();
        let len = points.len();

        if len == 0 {
            // empty set...?
            write!(f, "empty set!" )?;
        } else if len <= 10 {
            // print entire domain if its size <= 10
            for (i, p) in points.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", p.value())?;
            }
        } else {
            // print beginning and ending of domain if size > 10
            for i in 0..3 {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", points[i].value())?;
            }

            write!(f, ", ...")?;

            for i in (len - 3)..len {
                write!(f, ", {}", points[i].value())?;
            }
        }

        write!(f, "}}")
    }
}


#[cfg(test)]
mod tests {
    use std::{println};
    use std::collections::HashSet;
    use super::*;
    use lambdaworks_math::field::fields::u64_prime_field::{U64FieldElement, U64PrimeField, F17, FE17};
    use crate::reed_solomon::traits::relative_hamming_distance;
    use crate::utils::{index_to_coords};

    // Use original U64PrimeField<5> for actual calculations
    type F5 = U64PrimeField<5>;
    type FE5 = U64FieldElement<5>;

    type F7 = U64PrimeField<7>;
    type FE7 = U64FieldElement<7>;

    /// Print all 25 codewords of the RS [4,2,3] code over F_5.
    #[test]
    fn codeword_rs_4_2_3_over_f5() -> Result<(), ReedSolomonError>{
        let n = 4;
        let k = 2;
        let l = n - k + 1;

        // RS[4,2] with eval points {0,1,2,3}
        let eval_points: Vec<FE5> = (0u64..4u64).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, 2);

        println!("Testing on RS code: {}", code);

        let codewords = code.codewords()?;

        // There should be exactly 25 codewords (one per message).
        assert_eq!(codewords.len(), 25);

        // step 2) check all codewords are pairwise distinct.
        let n = codewords.len();
        for i in 0..n {
            for j in (i + 1)..n {
                assert_ne!(
                    codewords[i], codewords[j],
                    "duplicate codeword at indices ({}, {})", i, j
                );

                // Check that RS codewords are MDS-bounded (hamming distance btw 2 codewords <= l =
                // n-k+1)
                let d = hamming_distance(&codewords[i], &codewords[j]);
                println!("codewords {} and {}'s distance is: {}", i, j, d);
                assert!(
                    d >= l, "codewords {} and {}'s distance is not MDS bounded! {}", i, j, d
                );
            }
        }

        Ok(())
    }

    #[test]
    fn test_fact1_any_two_codewords_relative_distance_mu() -> Result<(), ReedSolomonError>{
        let n = 4;
        let k = 2;

        let domain: Vec<FE17> = (0u64..n).map(FE17::from).collect();
        const FIELD_SIZE: u64 = 17;
        let C: ReedSolomonCode<F17> = ReedSolomonCode::new(domain, k as usize);
        let num_of_cw: usize = FIELD_SIZE.pow(k as u32) as usize;

        let codewords = C.codewords()?;

        assert_eq!(codewords.len(), num_of_cw);

        // test Fact 1: any two codewords' relative distance is greater or equal to the minimal relative distance of the code C ( l/n)
        let mu = C.relative_min_distance();
        for (i, cw_i) in codewords.iter().enumerate() {
            for (_, cw_j) in codewords.iter().enumerate().skip(i + 1) {
                let re_dist_ij = relative_hamming_distance(cw_i, cw_j);
                assert!(re_dist_ij >= mu,
                        "codeword {}'s relative distance is not greater than or equal to the minimal relative distance of the code C (l/n) = {}",
                        i, mu
                );
            }
        }

        Ok(())
    }

    #[test]
    fn test_quotient_map() -> Result<(), ReedSolomonError>{
        ///https://www.youtube.com/watch?v=MBDBrEr2XQg
        /// slide ==> "Quotienting"
        let n = 5;
        let k = 3; // captures poly with degress ≤ k-1 = 2
        let l = n - k + 1; // l=d_min=3 ==> ρ_unique = floor(l-1/ 2)=1

        // RS[n=5, k=3]_F7 with eval points L={0,1,2,3,4}%7; {5, 6} ∉ L
        let eval_points: Vec<FE7> = (0u64..5u64).map(FE7::from).collect();

        // RS[F,L, d]
        let rs_k2: ReedSolomonCode<F7> = ReedSolomonCode::new(eval_points.clone(), k);
        let rs_k2_codebook = rs_k2.codewords()?;

        // RS[F,L, d-1]
        // For fact comparation
        let rs_k1: ReedSolomonCode<F7> = ReedSolomonCode::new(eval_points.clone(), k - 1);
        let rs_k1_codebook = rs_k1.codewords()?;

        // unique decodable distance = floor(n-k /2) = 1/5
        let rho_unique: f64 = 0.2;

        // choose delta other than for fun (=2/5)
        let delta: f64 = 0.4;

        // Choose a ∉ L, we use p-1 here for example
        let a = FE7::from(6u64);
        // hold quotient map
        let mut q: Vec<FE7> = Vec::with_capacity(n as usize);

        // Pick a "true" low-degree polynomial g(x) = 1 + x + x^2 over F5 (deg ≤ 2)
        // Its RS codeword over L: [g(0),g(1),g(2),g(3),g(4)] = [1,3,0,6,0]
        let f = vec![FE7::from(1u64), FE7::from(1u64), FE7::from(1u64)];
        let uX = rs_k2.encode(&f); // f_bar
        /// Fact1:
        /// 假如 u 即为 f_bar 并且 b=f(a)；则 q 一定在 RS[F,L,d-1]中
        let b = Polynomial::new(&f).evaluate(&a);
        for (i, x) in eval_points.iter().enumerate() {
            let denom = *x - a;
            assert_ne!(denom, FE7::zero(), "Denominator x-a must be non-zero since a ∉ L");

            let qi = ((uX[i] - b) / denom)
                .expect("division by non-zero denom should not fail");
            q.push(qi);
        }
        assert!(rs_k1_codebook.contains(&q), "q is not in RS_k1_codebook");

        q.clear();
        /// Fact2:
        /// u 为某个消息多项式 f (deg ≤ d) 在 L 上的求值
        /// 如果你在点 a 上给了一个值 b，而这个 b 不等于任何“可能接近 u 的低度多项式”在 a 处的取值，
        /// 那么把 u 做 quotient 得到的 q，就一定“离所有低一度 RS 码都很远”
        // Construct u by flipping 1 position (so u is δ-close to exactly this f)
        // u = [1,3,0,6,6] differs from g_cw=[1,3,0,6,0] in exactly 1 position
        // if modify 2 position, then because F_7 is too small, we cannot choose b out of g_bar
        // in the b-choose phase
        let u: Vec<FE7> = vec![FE7::from(1u64), FE7::from(3u64), FE7::from(0u64),
                               FE7::from(6u64), // can't change more
                               FE7::from(6u64)]; // can only change 1 pos, even tho delta=2/5
        // assert!((relative_hamming_distance(&u, &uX) - rho_unique).abs() < 1e-12);

        // List decodable within distance delta
        let list = rs_k2.list_decoder(&u, delta).expect("list decoding failed");

        // toggle following to check for the δ == ρ scenario
        // assert_eq!(list.len(), 1, "Expected unique list for unique decoding distance mu");
        // assert_eq!(list[0], g_cw, "The unique close codeword should be g_cw");
        // collect all distinct values g(a) among list candidates
        let mut ga_set: HashSet<FE7> = HashSet::new();
        for g_bar in list.iter() {
            let g = rs_k2.decode(g_bar).expect("decode failed");
            let g_poly = Polynomial::new(&g);
            let g_at_a = g_poly.evaluate(&a); // g(a)

            ga_set.insert(g_at_a);
        }

        // choose b ∈ F7 such that b ∉ {g(a)} for all g in g_set
        let b = (0u64..7u64)
            .map(FE7::from)
            .find(|cand| !ga_set.contains(cand))
            .expect("No available b: ga_set covered entire field (try smaller delta or larger field)");

        // --- Fact2: quotient map ---
        // Define q over L by: q(x) = (u(x) - b) / (x - a), for each x in L.
        // Since a ∉ L, all denominators are non-zero.
        for (i, x) in eval_points.iter().enumerate() {
            let denom = *x - a;
            assert_ne!(denom, FE7::zero(), "Denominator x-a must be non-zero since a ∉ L");

            let qi = ((u[i] - b) / denom)
                .expect("division by non-zero denom should not fail");
            q.push(qi);
        }

        // Fact2 claim: q is δ-far from RS[F, L, d-1], i.e. from RS with k' = k-1
        // In our parametrization: rs_k1 is RS[n=5, k=2], capturing degree < 2 polynomials.
        //
        // Check 1 (strong):
        // We'll compare against RS with degree < 1, i.e. constants (k=1)
        // a.k.a for every codeword in RS[F_5, L, 2], relative distance > delta.

        for (idx, cw) in rs_k1_codebook.iter().enumerate() {
            let dist = relative_hamming_distance(&q, cw);
            assert!(
                dist > delta,
                "Fact2 violated: found cw#{} in RS_k1 within distance {} <= delta {}.\nq={:?}\ncw={:?}",
                idx,
                dist,
                delta,
                q,
                cw
            );
        }

        // Check 2 (convenience): list decode within δ should return empty.
        // (This is equivalent if list_decoder enumerates all codewords.)
        let q_list = rs_k1
            .list_decoder(&q, delta)
            .expect("list decoding q against rs_k1 failed");
        assert!(
            q_list.is_empty(),
            "Fact2 violated: q is NOT δ-far; list_decoder found {} candidates",
            q_list.len()
        );

        Ok(())
    }

    #[test]
    #[ignore = "slow: proximity-gap experiment over large field"]
    fn test_exp_approximity_gap_theorem() -> Result<(), ReedSolomonError> {
        use super::*;
        use lambdaworks_math::field::fields::u64_prime_field::{U64FieldElement, U64PrimeField};

        // Larger prime field to better observe the |F| effect
        type Fp = U64PrimeField<65537>;
        type FEp = U64FieldElement<65537>;

        // RS parameters
        let n: usize = 5;
        let k: usize = 3; // deg < 3
        let eval_points: Vec<FEp> = (0u64..n as u64).map(FEp::from).collect();
        let code: ReedSolomonCode<Fp> = ReedSolomonCode::new(eval_points, k);

        // δ = 0.2 => at most 1 mismatch out of 5
        let delta: f64 = 0.2;

        // u0, u1: δ-close
        let close = code.find_delta_close_words(delta, 3)?;
        let u0 = close[0].clone();
        let u1 = close[1].clone();
        // let u2 = close[2].clone();

        assert!(code.is_delta_close(&u0, delta)?);
        assert!(code.is_delta_close(&u1, delta)?);
        // assert!(code.is_delta_close(&u2, delta)?);

        // u2: δ-far (random sampling)
        let far = code.find_delta_far_words(
            delta,
            1,
            SearchMode::RandomSampling {
                seed: 0xC0FFEE_u64,
                max_trials: 500_000,
            },
        )?;
        let u2 = far[0].clone();
        assert!(code.is_delta_far(&u2, delta)?);

        // u^(r) = u0 + r*u1 + r^2*u2
        // contrapositive intuition: even if only one component (u2) is δ-far,
        // random linear combination should still be δ-far with high probability.
        let num_r_samples: u64 = Fp::cardinality(); // full test
        let mut num_close = 0usize;

        for i in 0..num_r_samples {

            let r = FEp::from(i);
            let r2 = r * r;

            let ur: Vec<FEp> = (0..n)
                .map(|i| u0[i] + r * u1[i] + r2 * u2[i])
                .collect();

            if code.is_delta_close(&ur, delta)? {
                num_close += 1;
            }
        }

        let freq = (num_close as f64) / (num_r_samples as f64);
        println!(
            "[proximity-gap contrapositive demo] |F|={}, n={}, k={}, delta={}, close_count={}, samples={}, freq={}",
            Fp::cardinality(),
            n,
            k,
            delta,
            num_close,
            num_r_samples,
            freq
        );

        assert!(
            freq < 0.10,
            "Too many r made u^(r) δ-close (freq={}). Increase field size / samples or tweak delta.",
            freq
        );

        Ok(())
    }

    #[test]
    #[ignore = "slow-ish: correlated proximity experiment (but no codebook enumeration)"]
    fn test_exp_correlated_proximity() -> Result<(), ReedSolomonError> {
        use super::*;
        use std::collections::HashSet;
        use lambdaworks_math::field::fields::u64_prime_field::{U64FieldElement, U64PrimeField};

        // A larger prime field is fine here because we NEVER enumerate the codebook.
        type Fp = U64PrimeField<65537>;
        type FEp = U64FieldElement<65537>;

        // --- parameters ---
        let n: usize = 16;      // a bit larger than 5 to make the phenomenon clearer
        let k: usize = 3;       // deg < 3
        let delta: f64 = 0.25;  // t=floor(delta*n)=4 errors

        // eval domain L = {0,1,...,n-1}
        let eval_points: Vec<FEp> = (0u64..n as u64).map(FEp::from).collect();
        let code: ReedSolomonCode<Fp> = ReedSolomonCode::new(eval_points, k);

        // pick 't' distinct positions in [0, n)
        fn pick_positions(mut state: u64, n: usize, t: usize) -> (u64, Vec<usize>) {
            let mut used: HashSet<usize> = HashSet::with_capacity(t);
            while used.len() < t {
                state = xorshift64(state);
                used.insert((state as usize) % n);
            }
            let mut v: Vec<usize> = used.into_iter().collect();
            v.sort_unstable();
            (state, v)
        }

        // sample a random message (length k) and encode it
        fn sample_message_and_codeword(
            mut state: u64,
            q: u64,
            code: &ReedSolomonCode<Fp>,
            k: usize,
        ) -> (u64, Vec<FEp>, Vec<FEp>) {
            let mut msg: Vec<FEp> = Vec::with_capacity(k);
            for _ in 0..k {
                state = xorshift64(state);
                msg.push(FEp::from(state % q));
            }
            let cw = code.encode(&msg);
            (state, msg, cw)
        }

        // apply "+1" corruption on specified positions
        fn corrupt_at_positions(w: &mut [FEp], pos: &[usize]) {
            for &i in pos {
                // avoid move-out: clone the old value
                let old = w[i].clone();
                w[i] = old + FEp::one();
            }
        }

        // build linear combination of codewords: c0 + r*c1 + r^2*c2  (pointwise)
        fn combine3(c0: &[FEp], c1: &[FEp], c2: &[FEp], r: &FEp) -> Vec<FEp> {
            let r2 = r * r;
            (0..c0.len())
                .map(|i| c0[i].clone() + r.clone() * c1[i].clone() + r2.clone() * c2[i].clone())
                .collect()
        }

        // relative distance to witness codeword (no need for is_delta_close())
        fn rel_dist_to(w: &[FEp], cw: &[FEp]) -> f64 {
            relative_hamming_distance(w, cw)
        }

        // --- prepare 3 honest codewords c0,c1,c2 ---
        let q = Fp::cardinality();
        let mut state: u64 = 0xC0FFEE_BADC0FFE;

        let (s1, _m0, c0) = sample_message_and_codeword(state, q, &code, k);
        let (s2, _m1, c1) = sample_message_and_codeword(s1, q, &code, k);
        let (s3, _m2, c2) = sample_message_and_codeword(s2, q, &code, k);
        state = s3;

        // error budget: t positions
        let t: usize = ((delta * n as f64) + 1e-12).floor() as usize;
        assert!(t > 0, "choose delta so that t=floor(delta*n) > 0");

        // ==============
        // Case A: CORRELATED proximity (same error set E for all u_j)
        // ==============
        let (s4, e_pos) = pick_positions(state, n, t);
        state = s4;

        let mut u0_corr = c0.clone();
        let mut u1_corr = c1.clone();
        let mut u2_corr = c2.clone();
        corrupt_at_positions(&mut u0_corr, &e_pos);
        corrupt_at_positions(&mut u1_corr, &e_pos);
        corrupt_at_positions(&mut u2_corr, &e_pos);

        // sample r's and estimate frequency of "u^(r) is δ-close" witnessed by c^(r)
        let r_samples: u64 = Fp::cardinality(); // keep it reasonably fast
        let mut corr_close = 0usize;

        for i in 0..r_samples {
            let r = FEp::from(i);
            let ur = combine3(&u0_corr, &u1_corr, &u2_corr, &r);
            let cr = combine3(&c0, &c1, &c2, &r); // witness codeword in RS

            let dist = rel_dist_to(&ur, &cr);
            if dist <= delta {
                corr_close += 1;
            } else {
                // This should essentially never happen (mathematically dist <= t/n always).
                panic!(
                    "Correlated case unexpectedly δ-far: dist={}, delta={}, E_size={}, n={}",
                    dist, delta, t, n
                );
            }
        }

        let corr_freq = (corr_close as f64) / (r_samples as f64);
        println!(
            "[correlated proximity] n={}, k={}, |F|={}, delta={}, t={}, r_samples={}, close_freq={}",
            n, k, q, delta, t, r_samples, corr_freq
        );
        assert!(
            corr_freq > 0.99,
            "Correlated case should be almost always δ-close (witnessed by c^(r)). freq={}",
            corr_freq
        );

        // ==============
        // Case B: UNCORRELATED proximity (different error sets for u0,u1,u2)
        // ==============
        let (s5, e0) = pick_positions(state, n, t);
        let (s6, e1) = pick_positions(s5, n, t);
        let (s7, e2) = pick_positions(s6, n, t);
        state = s7;

        let mut u0_unc = c0.clone();
        let mut u1_unc = c1.clone();
        let mut u2_unc = c2.clone();
        corrupt_at_positions(&mut u0_unc, &e0);
        corrupt_at_positions(&mut u1_unc, &e1);
        corrupt_at_positions(&mut u2_unc, &e2);

        let mut unc_close = 0usize;
        for i in 0..r_samples {
            let r = FEp::from(i);
            let ur = combine3(&u0_unc, &u1_unc, &u2_unc, &r);
            let cr = combine3(&c0, &c1, &c2, &r);

            let dist = rel_dist_to(&ur, &cr);
            if dist <= delta {
                unc_close += 1;
            }
        }

        let unc_freq = (unc_close as f64) / (r_samples as f64);
        println!(
            "[uncorrelated baseline] n={}, k={}, |F|={}, delta={}, t={}, r_samples={}, close_freq={}",
            n, k, q, delta, t, r_samples, unc_freq
        );

        // We only need a qualitative separation.
        // If this ever becomes flaky, increase n, or increase r_samples, or reduce delta a bit (keeping t>0).
        assert!(
            unc_freq < 0.50,
            "Uncorrelated case should have substantially lower close frequency. freq={}",
            unc_freq
        );

        Ok(())
    }

    #[test]
    fn test_rs_8fold_is_still_rs_codeword() -> Result<(), ReedSolomonError> {
        // 1) Import the 8-fold coefficient folding you just implemented
        use lambdaworks_stark::fri::fri_functions::fold_polynomial_fft;
        use lambdaworks_math::polynomial::Polynomial;

        // 2) Field setup (keep the same field as your previous attempt)
        const MODULUS: u64 = 293;
        type Fp = lambdaworks_math::field::fields::u64_prime_field::U64PrimeField<MODULUS>;
        type FE = lambdaworks_math::field::element::FieldElement<Fp>;

        // 3) Choose RS parameters so that:
        //    - 8-fold is NON-CONSTANT
        //    - compressed codebook size q^{k'} is <= MAX_CODEWORDS
        //
        // We enforce k' = ceil(k/8) = 2  -> k ∈ [9..16], pick k=9 (minimal)
        let n: usize = 64;
        let k: usize = 9;
        let w: usize = 3; // 8-fold

        let k_compressed: usize = (k + (1usize << w) - 1) >> w; // ceil(k / 8)
        assert_eq!(k_compressed, 2);

        // Evaluation set L = {0,1,...,n-1} ⊂ Fp, distinct because n < p.
        let eval_points: Vec<FE> = (0u64..(n as u64)).map(FE::from).collect();

        // Compressed RS[n, k_compressed]
        let rs_compressed: ReedSolomonCode<Fp> = ReedSolomonCode::new(eval_points.clone(), k_compressed);

        // Non-zero folding challenge
        let beta = FE::from(5u64);

        // 4) Construct a message polynomial f(X) of degree < k,
        //    with coefficients only at positions 0 and 8 to guarantee the 8-fold is linear and non-constant:
        //
        //    f(X) = a0 + a8 * X^8
        //    After 8-fold: g(X) = a0 + a8 * X
        //
        // This ensures:
        //   - g is NOT constant (degree 1)
        //   - g degree < k_compressed (=2), so g|_L must be in RS[n,2].
        let mut coeffs = vec![FE::zero(); k];
        coeffs[0] = FE::from(3u64); // a0
        coeffs[8] = FE::from(7u64); // a8
        let f = Polynomial::new(&coeffs);
        assert!(f.degree() < k);

        // 5) Fold coefficients: g = 8-fold(f, beta)
        let g = fold_polynomial_fft(&f, &beta, w);

        // g should be linear (non-constant)
        assert_eq!(g.degree(), 1);

        // 6) Form the folded codeword u_fold = g|_L
        let u_fold: Vec<FE> = eval_points.iter().map(|x| g.evaluate(x)).collect();

        // 7) Verify membership via codebook enumeration (safe now: 293^2 = 85849 <= 1,048,576)
        let rs_compressed_codebook = rs_compressed.codewords()?;
        assert!(
            rs_compressed_codebook.contains(&u_fold),
            "8-fold codeword should lie in RS[n, ceil(k/8)]"
        );

        Ok(())
    }



    /// Full enumeration test over F_5^4 to verify the unique decoding
    /// distance (Fact 3) for the [4,2,3] Reed–Solomon code.
    ///
    /// Construction:
    ///   Message: m = (m0, m1) ∈ F_5^2
    ///   P(x) = m0 + m1 x
    ///   eval_points = [0,1,2,3]
    ///   Codeword: c = (P(0), P(1), P(2), P(3))
    ///
    /// Non-zero P(x) has at most one root in F_5, so any non-zero codeword
    /// has at most one zero coordinate → weight >= 3 → [4,2,3] MDS code.
    ///
    /// The Unique Decoding Distance is defined as l/2 for l = |μ(C)|₀
    ///
    /// This test checks that for every w ∈ F₅⁴ there is at most one codeword
    /// u ∈ C such that HammingDistance(u, w) <= 1, which is exactly the
    /// statement of Fact 3 in the slide.
    #[test]
    fn test_fact3_unique_decoding_radius_full_enum_f5() -> Result<(), ReedSolomonError> {
        let p: u64 = 5; // prime base 𝔽ₚ = F₅

        let n: u64 = 4; // 𝔽ₚ⁴
        let k: u64 = 2;
        let total_num_w: u64 = p.pow(n as u32); // total num of vectors in F₅⁴

        // Build RS over 𝔽ₚ with n = 4, k = 2, eval_points = {0,1,2,3}.
        let eval_points: Vec<FE5> = (0u64..n).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, k as usize);

        // Basic sanity checks.
        assert_eq!(code.length(), n as usize);
        assert_eq!(code.dimension(), k as usize);
        assert_eq!(code.minimal_distance(), (n - k + 1) as usize);
        assert!(code.is_mds(), "this RS code should be MDS");

        let l = code.minimal_distance();
        let radius: usize = l / 2; // by def: unique decoding distance
        assert_eq!(radius, 1);

        // Enumerate all messages in F_5^2
        let codewords = code.codewords()?;

        // Enumerate all w in F_5^4
        for w_idx in 0..total_num_w {
            let coord = index_to_coords::<4>(w_idx, 5);

            let w: Vec<FE5> = coord.iter().map(|&x| FE5::from(x)).collect();

            let cnt = codewords
                                .iter()
                                .filter(|cw| hamming_distance(cw, &w) <= radius)
                                .count();

            assert!(
                cnt <= 1,
                "Invalid results: found {cnt} codewords within radius {radius} of w = {:?}",
                coord
            );
        }

        println!("Checked codewords");

        Ok(())
    }

    #[test]
    fn test_list_decoder_tiny_rs_1_1_over_f5() -> Result<(), ReedSolomonError>{
        let n = 1;
        let k = 1;

        let eval_points: Vec<FE5> = (0u64..n as u64).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, k);

        // enumerate w = [a]
        for a in 0u64..5 {
            let message = vec![FE5::from(a)];
            let cw = code.encode(&message);
            let w = cw.clone();

            let list = code.list_decoder(&w, 0.0)?; // 只允许距离 0

            assert_eq!(
                list.len(),
                1,
                "delta = 0.0 时，w = [{a}] has exactly one codeword match"
            );
            assert_eq!(list[0], cw, "codeword should match with message perfectly!");
        }

        Ok(())
    }

    /// Medium codebook: RS[4,2,3] over F5.
    /// make 1 error symbol from a codeword；
    /// - delta < dist => empty list
    /// - delta = dist => exactly one match
    #[test]
    fn test_list_decoder_medium_rs_4_2_3_single_error() -> Result<(), ReedSolomonError> {
        let n = 4;
        let k = 2;

        let eval_points: Vec<FE5> = (0u64..n as u64).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, k);

        // a message, use [1,2] as an example
        let message = vec![FE5::from(1), FE5::from(2)];
        let cw = code.encode(&message);

        // one error distance from message => w
        let mut w = cw.clone();
        w[1] = w[1] + FE5::from(1u64);

        let dist = relative_hamming_distance(&cw, &w); // relative distance (== 1/4)

        // 1) if delta < dist ==> {∅}
        let list_tight = code.list_decoder(&w, dist - 1e-9)?;
        assert!(
            list_tight.is_empty(),
            "if delta < dist, should be empty list, len = {}",
            list_tight.len()
        );

        // 2) if delta == dist ==> {c}
        let list = code.list_decoder(&w, dist)?;
        assert_eq!(
            list.len(),
            1,
            "delta == dist, should contain only 1 codeword, len = {}",
            list.len()
        );
        assert_eq!(
            list[0], cw,
            "returns the original codeword，corresponding to the message = (1,2)"
        );

        Ok(())
    }

    /// Larger codebook: RS[6,4] over F17.
    /// codebook size = 17⁴ = 83521 for scenarios cannot be verified easily
    #[test]
    fn test_list_decoder_large_rs_6_4_over_f17_single_error() -> Result<(), ReedSolomonError> {
        let n = 6;
        let k = 4;

        // eval points = {0,1,2,3,4,5}
        let eval_points: Vec<FE17> = (0u64..n as u64).map(FE17::from).collect();
        let code: ReedSolomonCode<F17> = ReedSolomonCode::new(eval_points, k);

        // a random message, use [3,5,7,11] as an example
        let message = vec![
            FE17::from(3),
            FE17::from(5),
            FE17::from(7),
            FE17::from(11),
        ];
        let cw = code.encode(&message);

        // create 1 symbol error
        let mut w = cw.clone();
        w[0] = w[0] + FE17::from(1u64);

        let radius = relative_hamming_distance(&cw, &w); // 1/6

        // delta = dist ==> {c}
        let list = code.list_decoder(&w, radius)?;
        assert_eq!(
            list.len(),
            1,
            "large codebook 下，delta = dist, list len = {}",
            list.len()
        );
        assert_eq!(
            list[0], cw,
            "large codebook unmatched original codeword"
        );

        Ok(())
    }

    #[test]
    fn test_johnson_bound_rs_4_2_3_over_f5_full_enum() -> Result<(), ReedSolomonError> {
        let n: usize = 4;
        let k: usize = 2;

        let eval_points: Vec<FE5> = (0u64..n as u64).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, k);

        // μ = (n-k+1)/n = 3/4
        let mu = (code.minimal_distance() as f64) / (code.length() as f64);
        assert!((mu - 0.75).abs() < 1e-12);

        // Johnson radius: 1 - sqrt(1 - μ) = 0.5
        let j_radius = 1.0 - (1.0 - mu).sqrt();
        assert!((j_radius - 0.5).abs() < 1e-12);

        // choose δ strictly inside Johnson radius
        let delta = 0.25;
        assert!(delta > 0.0 && delta < j_radius);

        // Johnson bound should be 1 in this case
        let jb = code.johnson_bound(delta);
        assert_eq!(jb, 4);

        // Enumerate all w ∈ F5^4: 5^4 = 625
        let total_w = 5u64.pow(n as u32);
        for idx in 0..total_w {
            let coords = crate::utils::index_to_coords::<4>(idx, 5);
            let w: Vec<FE5> = coords.iter().map(|&x| FE5::from(x)).collect();

            let list = code.list_decoder(&w, delta)?;
            assert!(
                list.len() <= jb,
                "Johnson bound violated: |List| = {}, bound = {}, w = {:?}",
                list.len(),
                jb,
                coords
            );
        }

        Ok(())
    }


    /// Test basic decode: round-trip encode → decode with no errors
    #[test]
    fn test_decode_no_errors() {
        // RS[7, 3] over F_97
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 7;
        let k = 3;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        // Test message [5, 10, 15]
        let message = vec![FE97::from(5), FE97::from(10), FE97::from(15)];
        let codeword = code.encode(&message);

        // Decode the codeword
        let decoded = code.decode(&codeword).expect("decode should succeed");

        assert_eq!(decoded, message, "decoded message should match original");
    }

    /// Test decode with multiple random messages
    #[test]
    fn test_decode_round_trip_multiple() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 10;
        let k = 5;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        // Test with several different messages
        let test_messages = vec![
            vec![FE97::from(1), FE97::from(2), FE97::from(3), FE97::from(4), FE97::from(5)],
            vec![FE97::from(0), FE97::from(0), FE97::from(0), FE97::from(0), FE97::from(1)],
            vec![FE97::from(10), FE97::from(20), FE97::from(30), FE97::from(40), FE97::from(50)],
        ];

        for message in test_messages {
            let codeword = code.encode(&message);
            let decoded = code.decode(&codeword).expect("decode should succeed");
            assert_eq!(decoded, message, "round-trip failed for message {:?}", message);
        }
    }

    /// Test erasure decoding with no erasures
    #[test]
    fn test_erasure_decode_no_erasures() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 7;
        let k = 3;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        let message = vec![FE97::from(5), FE97::from(10), FE97::from(15)];
        let codeword = code.encode(&message);

        // Convert to Option (no erasures)
        let received: Vec<Option<FE97>> = codeword.into_iter().map(Some).collect();
        let decoded = code.decode_with_erasures(&received).expect("decode should succeed");

        assert_eq!(decoded, message);
    }

    /// Test erasure decoding with 1 erasure
    #[test]
    fn test_erasure_decode_one_erasure() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 7;
        let k = 3;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        let message = vec![FE97::from(5), FE97::from(10), FE97::from(15)];
        let codeword = code.encode(&message);

        // Erase position 0
        let mut received: Vec<Option<FE97>> = codeword.into_iter().map(Some).collect();
        received[0] = None;

        let decoded = code.decode_with_erasures(&received).expect("decode should succeed");
        assert_eq!(decoded, message, "should recover from 1 erasure");
    }

    /// Test erasure decoding with exactly k erasures (minimum needed)
    #[test]
    fn test_erasure_decode_exactly_k_received() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 7;
        let k = 3;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        let message = vec![FE97::from(5), FE97::from(10), FE97::from(15)];
        let codeword = code.encode(&message);

        // Erase first n-k symbols, leaving exactly k
        let mut received: Vec<Option<FE97>> = codeword.into_iter().map(Some).collect();
        for i in 0..(n - k) {
            received[i] = None;
        }

        let decoded = code.decode_with_erasures(&received).expect("decode should succeed");
        assert_eq!(decoded, message, "should recover with exactly k symbols");
    }

    /// Test erasure decoding with maximum erasures (n - k)
    #[test]
    fn test_erasure_decode_max_erasures() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 10;
        let k = 4;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        let message = vec![FE97::from(1), FE97::from(2), FE97::from(3), FE97::from(4)];
        let codeword = code.encode(&message);

        // Erase exactly n-k = 6 symbols (maximum allowed)
        let mut received: Vec<Option<FE97>> = codeword.into_iter().map(Some).collect();
        for i in 0..6 {
            received[i] = None;
        }

        let decoded = code.decode_with_erasures(&received).expect("decode should succeed");
        assert_eq!(decoded, message, "should recover from maximum erasures");
    }

    /// Test erasure decoding with random erasure patterns
    #[test]
    fn test_erasure_decode_random_positions() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 10;
        let k = 4;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        let message = vec![FE97::from(7), FE97::from(14), FE97::from(21), FE97::from(28)];
        let codeword = code.encode(&message);

        // Erase positions 1, 3, 5 (3 erasures < n-k = 6)
        let mut received: Vec<Option<FE97>> = codeword.into_iter().map(Some).collect();
        received[1] = None;
        received[3] = None;
        received[5] = None;

        let decoded = code.decode_with_erasures(&received).expect("decode should succeed");
        assert_eq!(decoded, message, "should recover from random erasure pattern");
    }

    /// Test error case: too many erasures (more than n - k)
    #[test]
    fn test_erasure_decode_too_many_erasures() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 7;
        let k = 3;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        let message = vec![FE97::from(5), FE97::from(10), FE97::from(15)];
        let codeword = code.encode(&message);

        // Erase n-k+1 = 5 symbols (too many)
        let mut received: Vec<Option<FE97>> = codeword.into_iter().map(Some).collect();
        for i in 0..5 {
            received[i] = None;
        }

        let result = code.decode_with_erasures(&received);
        assert!(result.is_err(), "should fail with too many erasures");
        assert_eq!(result.unwrap_err(), DecodeError::TooManyErrors);
    }

    /// Test error case: invalid received length
    #[test]
    fn test_decode_invalid_length() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 7;
        let k = 3;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        // Try to decode with wrong length
        let received = vec![FE97::from(1), FE97::from(2), FE97::from(3)]; // length 3, expected 7

        let result = code.decode(&received);
        assert!(result.is_err(), "should fail with invalid length");
        match result.unwrap_err() {
            DecodeError::InvalidWordLength { expected, got } => {
                assert_eq!(expected, 7);
                assert_eq!(got, 3);
            }
            _ => panic!("expected InvalidWordLength error"),
        }
    }

    /// Test decode with all-zeros message
    #[test]
    fn test_decode_zero_message() {
        // type F97 = U64PrimeField<97>;
        type FE97 = U64FieldElement<97>;

        let n = 7;
        let k = 3;
        let eval_points: Vec<FE97> = (1..=n).map(|i| FE97::from(i as u64)).collect();
        let code = ReedSolomonCode::new(eval_points, k);

        let message = vec![FE97::from(0), FE97::from(0), FE97::from(0)];
        let codeword = code.encode(&message);
        let decoded = code.decode(&codeword).expect("decode should succeed");

        assert_eq!(decoded, message, "should handle all-zeros message");
    }

    /// Test is_delta_close: check if a word is within relative distance delta from some codeword
    #[test]
    fn test_is_delta_close() -> Result<(), ReedSolomonError> {
        let n = 4;
        let k = 2;

        // RS[4,2,3] over F5
        let eval_points: Vec<FE5> = (0u64..n as u64).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, k);

        // Encode a message to get a codeword
        let message = vec![FE5::from(1), FE5::from(2)];
        let cw = code.encode(&message);

        // Test 1: Exact codeword should be 0-close (delta = 0)
        assert!(
            code.is_delta_close(&cw, 0.0)?,
            "exact codeword should be 0-close"
        );

        // Test 2: Create a word with 1 error
        let mut w_one_error = cw.clone();
        w_one_error[0] = w_one_error[0] + FE5::from(1u64); // flip one symbol

        let dist = relative_hamming_distance(&cw, &w_one_error); // dist = 1/4 = 0.25

        // Word should NOT be delta-close when delta < dist
        assert!(
            !code.is_delta_close(&w_one_error, dist - 0.01)?,
            "word should not be delta-close when delta < distance"
        );

        // Word SHOULD be delta-close when delta >= dist
        assert!(
            code.is_delta_close(&w_one_error, dist)?,
            "word should be delta-close when delta = distance"
        );

        assert!(
            code.is_delta_close(&w_one_error, dist + 0.01)?,
            "word should be delta-close when delta > distance"
        );

        // Test 3: Create a word far from all codewords
        // For RS[4,2,3], minimal distance is 3, so two different codewords differ in at least 3 positions
        // A random word is likely not close to any codeword at small delta
        let random_word = vec![FE5::from(4), FE5::from(3), FE5::from(2), FE5::from(1)];

        // Very small delta should likely return false (unless by chance it's close to some codeword)
        let is_close = code.is_delta_close(&random_word, 0.0)?;
        // This will be false unless random_word happens to be a codeword
        // We can't assert definitively without checking, but we can test the function works
        println!("Random word is 0-close: {}", is_close);

        Ok(())
    }
}
