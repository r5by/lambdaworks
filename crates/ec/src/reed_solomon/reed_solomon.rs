use alloc::vec::Vec;
use core::marker::PhantomData;
use core::fmt;

use lambdaworks_math::field::traits::IsField;

use crate::reed_solomon::traits::{
    hamming_distance, DecodeError, IsLinearCode, IsMDSCode, FE,
};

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
    eval_points: Vec<FE<F>>,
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
            eval_points,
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

        Ok(evaluate_polynomial_on_points(message, &self.eval_points))
    }

    /// Internal helper used by `decode()` in the future to access the
    /// evaluation points if needed.
    pub fn evaluation_points(&self) -> &[FE<F>] {
        &self.eval_points
    }
}

/// Naive polynomial evaluation backend: Horner's method on each point.
///
/// This function is intentionally free-standing so that later you can
/// introduce alternative backends (FFT/NTT, GPU kernels, batched matrix
/// multiplication, etc.) behind the same signature:
///
///     fn evaluate_polynomial_on_points<F: IsField>(
///         coeffs: &[FE<F>],
///         points: &[FE<F>],
///     ) -> Vec<FE<F>>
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

    fn decode(&self, _received: &[FE<F>]) -> Result<Vec<FE<F>>, DecodeError> {
        // A full RS decoder (errors+erasures) is non-trivial and will be
        // implemented later. For now, expose a clear "not implemented" error.
        Err(DecodeError::NotImplemented)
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
    use super::*;
    use lambdaworks_math::field::fields::u64_prime_field::{U64FieldElement, U64PrimeField};
    use crate::utils::{index_to_coords};

    // Finite field F_5 for the full enumeration example.
    type F5 = U64PrimeField<5>;
    type FE5 = U64FieldElement<5>;

    /// Print all 25 codewords of the RS [4,2,3] code over F_5.
    #[test]
    fn codeword_rs_4_2_3() {
        let n = 4;
        let k = 2;
        let l = n - k + 1;

        // RS[4,2] with eval points {0,1,2,3}
        let eval_points: Vec<FE5> = (0u64..4u64).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, 2);

        println!("Testing on RS code: {}", code);

        // Enumerate all messages m = (a,b) in F_5^2
        let mut codewords: Vec<Vec<FE5>> = Vec::new();

        // step 1) encode all messages
        let mut i = 0;
        for a in 0u64..5 {
            for b in 0u64..5 {
                let message = [FE5::from(a), FE5::from(b)];
                let cw = code.encode(&message);
                // convert FE5 → u64 for clean printing
                let cw_vals: Vec<u64> = cw.iter().map(|x| *x.value()).collect();

                println!("{}: m = ({}, {}), c(m) = {:?}", i, a, b, cw_vals);
                codewords.push(cw);

                i += 1;
            }
        }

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

                // Check that codewords are MDS-bounded (hamming distance btw 2 codewords <= l =
                // n-k+1)
                let d = hamming_distance(&codewords[i], &codewords[j]);
                println!("codewords {} and {}'s distance is: {}", i, j, d);
                assert!(
                    d >= l, "codewords {} and {}'s distance is not MDS bounded! {}", i, j, d
                );
            }
        }
    }

    /// Full enumeration test over F_5^4 to verify the unique decoding
    /// radius (Fact 3) for the [4,2,3] Reed–Solomon code.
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
    /// Here l = 3, so the "unique decoding radius" is any integer r with
    /// r < l/2 = 1.5 → r = 1.
    ///
    /// This test checks that for every w ∈ F_5^4 there is at most one codeword
    /// u ∈ C such that HammingDistance(u, w) <= 1, which is exactly the
    /// statement of Fact 3 in the slide.
    #[test]
    fn unique_decoding_radius_full_enum_f5() {
        // Build RS over F_5 with n = 4, k = 2, eval_points = 0,1,2,3.
        let eval_points: Vec<FE5> = (0u64..4u64).map(FE5::from).collect();
        let code: ReedSolomonCode<F5> = ReedSolomonCode::new(eval_points, 2);

        // Basic sanity checks.
        assert_eq!(code.length(), 4);
        assert_eq!(code.dimension(), 2);
        assert_eq!(code.minimal_distance(), 3);
        assert!(code.is_mds(), "this RS code should be MDS");

        let l = code.minimal_distance();
        let radius: usize = (l - 1) / 2; // floor((l-1)/2) = 1
        assert_eq!(radius, 1);

        // Enumerate all messages in F_5^2
        let mut messages: Vec<Vec<FE5>> = Vec::new();
        for a in 0u64..5 {
            for b in 0u64..5 {
                messages.push(vec![FE5::from(a), FE5::from(b)]);
            }
        }

        // Encode to codewords
        let codewords: Vec<Vec<FE5>> = messages
            .iter()
            .map(|m| code.encode(m))
            .collect();

        // Enumerate all w in F_5^4
        let q: u64 = 5; // prime base
        const N: usize = 4; // dimension
        let total_num_w: u64 = q.pow(N as u32); // total num of vectors in F_5^4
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
    }
}
