use alloc::vec::Vec;
use core::marker::PhantomData;
use core::fmt;

use lambdaworks_math::field::traits::{FieldWithCardinality, IsField};
use lambdaworks_math::polynomial::Polynomial;

use crate::reed_solomon::traits::{hamming_distance, relative_hamming_distance, DecodeError, IsLinearCode, IsMDSCode, FE};
use crate::utils::index_to_coords_dynamic;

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

/// Given a w ∈ Fⁿ and δ, returns a list of codewords whose relative distance is less than δ
pub trait IsListDecodable<F>: IsLinearCode<F>
where
    F: IsField + FieldWithCardinality
{
    fn list_decoder(&self, w: &[FE<F>], delta: f64) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError> ;

    fn codewords (&self) -> Result<Vec<Vec<FE<F>>>, ReedSolomonError>;

    fn check_codebook_size(&self, q: u64) -> Result<u64, ReedSolomonError>;

    fn is_delta_close(&self, w: &[FE<F>], delta: f64) -> Result<bool, ReedSolomonError>;
    fn is_delta_far(&self, w: &[FE<F>], delta: f64) -> Result<bool, ReedSolomonError>;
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

    /// δ-close
    /// Decide if w ∈ Fⁿ is δ-close to codewords C:
    ///     ∃ c ∈ C, s.t. Δ(c, w) ≤ δ, then w is δ-close to C
    fn is_delta_close(
        &self,
        w: &[FE<F>],
        delta: f64,
    ) -> Result<bool, ReedSolomonError> {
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
        let total = self.check_codebook_size(q)?; // q^k (already bounded)

        // condition: Hamming(c,w)/n ≤ delta  ⇔  Hamming(c,w) ≤ delta*n
        // use floor with a tiny epsilon to avoid cases like 0.25*4 becoming 0.999999999...
        let max_err = ((delta * self.n as f64) + 1e-12).floor() as usize;

        // Enumerate all messages in F^k by interpreting idx in base q
        for idx in 0..total {
            // decode idx0 into message digits (base q)
            let message: Vec<FE<F>> = index_to_coords_dynamic(idx, q, self.k)
                .iter()
                .map(|x| FE::<F>::from(*x))
                .collect();

            // Check closeness without allocating the full codeword:
            // For each alpha_i, compute P(alpha_i) by Horner and compare to w[i].
            let mut mismatches = 0usize;

            for (i, alpha) in self.eval_domain.iter().enumerate() {
                // Horner evaluation of P(x) with coefficients = message
                let mut acc = FE::<F>::zero();
                for c in message.iter().rev() {
                    acc = acc * alpha + c;
                }

                if acc != w[i] {
                    mismatches += 1;
                    if mismatches > max_err {
                        break; // early prune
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
