// crates/ec/src/traits.rs

#![allow(clippy::op_ref)]

use alloc::vec::Vec;
use core::fmt;

use lambdaworks_math::field::element::FieldElement;
use lambdaworks_math::field::traits::IsField;

/// Convenience alias for a field element over F.
pub type FE<F> = FieldElement<F>;

/// Hamming weight: |u|_0 = number of non-zero coordinates.
#[inline]
pub fn hamming_weight<F: IsField>(word: &[FE<F>]) -> usize {
    let zero = FE::<F>::zero();
    // word.iter() has type Iterator<Item = &FE<F>>
    // filter's closure sees &&FE<F>, so `*x` is &FE<F>
    word.iter().filter(|x| *x != &zero).count()
}

/// Hamming distance: |u - v|₀.
#[inline]
pub fn hamming_distance<F: IsField>(u: &[FE<F>], v: &[FE<F>]) -> usize {
    debug_assert_eq!(u.len(), v.len(), "Hamming distance: length mismatch");

    u.iter()
        .zip(v.iter())
        // a, b : &&FE<F>; *a, *b : &FE<F>
        // we only care whether coordinates are equal, no need to subtract
        .filter(|(a, b)| *a != *b)
        .count()
}

/// Relative Hamming distance: Δ(u, v) = |u - v|₀ / n ∈ [0, 1]
#[inline]
pub fn relative_hamming_distance<F: IsField>(u: &[FE<F>], v: &[FE<F>]) -> f64 {
    let n = u.len();
    let d = hamming_distance(u, v) as f64;
    d / (n as f64)
}

/// Generic decoding error type for linear codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The received word length does not match the code length.
    InvalidWordLength { expected: usize, got: usize },

    /// Too many errors/erasures for the chosen decoding algorithm.
    TooManyErrors,

    /// Decoding failed (e.g. interpolation or solving linear system failed).
    DecodingFailure,

    /// Placeholder for not-yet-implemented decoders.
    NotImplemented,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::InvalidWordLength { expected, got } => {
                write!(f, "invalid word length: expected {}, got {}", expected, got)
            }
            DecodeError::TooManyErrors => write!(f, "too many errors / erasures"),
            DecodeError::DecodingFailure => write!(f, "decoding failure"),
            DecodeError::NotImplemented => write!(f, "decoding not implemented yet"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DecodeError {}

/// Base trait for linear codes over a field F.
///
/// Semantically this represents a linear subspace C ⊆ F^n of dimension k,
/// together with an encoding map F^k → F^n, and (optionally) a decoding map
/// F^n → F^k.
pub trait IsLinearCode<F: IsField> {
    /// Code length n (number of symbols in a codeword).
    fn length(&self) -> usize;

    /// Code dimension k (number of symbols in a message).
    fn dimension(&self) -> usize;

    /// Code minimum Hamming distance l = min_{0 ≠ u ∈ C} a.k.a |u|₀ ≥ l
    /// |u|₀ is the manning weight of u, for u ≠ 0 ∈ C
    fn minimal_distance(&self) -> usize;

    /// Linear encoder: Fᵏ → Fⁿ.
    ///
    /// Implementations should assume `message.len() == k`. They can either:
    /// - assert / panic on mismatch, or
    /// - return a fixed-length Vec and let upper layers handle mismatches.
    fn encode(&self, message: &[FE<F>]) -> Vec<FE<F>>;

    /// Decoder: Fⁿ → Fᵏ.
    ///
    /// In general this may be:
    /// - a bounded-distance decoder,
    /// - an erasure-only decoder,
    /// - or the ML / nearest-codeword decoder (rare in practice).
    fn decode(&self, received: &[FE<F>]) -> Result<Vec<FE<F>>, DecodeError>;

    /// Code rate R = k / n.
    #[inline]
    fn rate(&self) -> f64 {
        self.dimension() as f64 / self.length() as f64
    }

    /// Expansion factor = n / k.
    ///
    /// This is often used in erasure-coding and LDE contexts to measure how
    /// much the input is "expanded" by encoding.
    #[inline]
    fn expansion_factor(&self) -> f64 {
        self.length() as f64 / self.dimension() as f64
    }

    /// Relative min weight of code C:
    /// μ = μ(C) = l / n.
    #[inline]
    fn relative_min_weight(&self) -> f64 {
        self.minimal_distance() as f64 / self.length() as f64
    }

    /// Johnson bound on list size.
    ///
    /// For a code C ⊆ Fⁿ with minimal relative distance μ,
    /// if 0 < δ < 1 - sqrt(1 - μ), then:
    ///
    ///   |List[w, C, δ]| ≤ 1/ε_δ
    ///
    /// where ε_δ := 2 * sqrt(1 - μ) * (1 - sqrt(1 - μ) - δ).
    ///
    /// We return ceil(1/ε_δ) as an integer bound.
    /// b.c. we use it to:
    /// |List(w,C,δ)| ≤ 1/ε_δ so the lhs is always an integer
    /// NOTE: if δ ↑ 1−sqrt(1−μ), johnson bound is approaching infinity (blows up), therefore
    /// johnson bound is not a tight bound, given limited information (only delta), we can only
    /// declare it's a formally valid bound (instead of a always-meaningful one)
    #[inline]
    fn johnson_bound(&self, delta: f64) -> usize {
        let mu = self.relative_min_weight();
        let sqrt_1_minus_mu = (1.0 - mu).sqrt();
        let johnson_radius = 1.0 - sqrt_1_minus_mu;
        debug_assert!(delta > 0.0 && delta < johnson_radius, "Johnson bound condition not satisfied: 0 < {} \
        < 1 - sqrt(1 - {})", delta, mu);

        let rhs_last_term = johnson_radius - delta;
        let bound = 1.0 / (2.0 * sqrt_1_minus_mu * rhs_last_term);
        bound.ceil() as usize
    }
}

/// Trait for MDS (Maximum Distance Separable) codes.
///
/// For an [n, k] MDS code we have minimum distance:
///     d = n - k + 1
///
/// Any concrete code type that:
///  - implements `IsLinearCode<F>`, and
///  - mathematically satisfies the MDS property,
/// can simply implement:
///
///     impl<F: IsField> IsMDSCode<F> for MyCode<F> {}
///
/// to inherit the default distance-related methods.
pub trait IsMDSCode<F: IsField>: IsLinearCode<F> {
    /// Singleton bound distance for this [n, k] code: n - k + 1.
    #[inline]
    fn singleton_bound_distance(&self) -> usize {
        self.length().saturating_sub(self.dimension()) + 1
    }

    /// Check whether this code *mathematically* satisfies the MDS property:
    ///     minimal_distance() == n - k + 1
    ///
    /// For a true MDS code this should return true.
    #[inline]
    fn is_mds(&self) -> bool {
        self.minimal_distance() == self.singleton_bound_distance()
    }

    /// Relative minimum distance μ(C) = l / n, using the actual minimal_distance().
    #[inline]
    fn relative_min_distance(&self) -> f64 {
        self.minimal_distance() as f64 / self.length() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::marker::PhantomData;
    use lambdaworks_math::field::fields::u64_prime_field::{U64FieldElement, U64PrimeField};

    // Finite field F_97 for tests.
    pub type F97 = U64PrimeField<97>;
    pub type FE97 = U64FieldElement<97>;

    // For brute-force testing of enumeration of all codewords
    // pub type F5 = U64PrimeField<5>;
    // pub type FE5 = U64FieldElement<5>;

    /// A simple [n, k, l] linear code example over F_97.
    ///
    /// In tests we will use (n=8, k=5, l=3), which is *not* MDS because
    /// for [n=8, k=5] the Singleton bound says l >= n - k + 1 = 4.
    struct ExampleNonMDSCode<F: IsField> {
        n: usize,
        k: usize,
        l: usize,
        _field: PhantomData<F>,
    }

    impl<F: IsField> ExampleNonMDSCode<F> {
        fn new(n: usize, k: usize, l: usize) -> Self {
            assert!(n > 0);
            assert!(k > 0 && k <= n);
            assert!(l > 0 && l <= n);
            Self {
                n,
                k,
                l,
                _field: PhantomData,
            }
        }
    }

    impl<F: IsField> IsLinearCode<F> for ExampleNonMDSCode<F> {
        fn length(&self) -> usize {
            self.n
        }

        fn dimension(&self) -> usize {
            self.k
        }

        fn minimal_distance(&self) -> usize {
            self.l
        }

        fn encode(&self, message: &[FE<F>]) -> Vec<FE<F>> {
            assert_eq!(
                message.len(),
                self.k,
                "ExampleNonMDSCode expects {}-symbol messages",
                self.k
            );

            // Very simple systematic linear encoder for the concrete test case k = 5, n = 8:
            //
            //   c0..c4 = m0..m4
            //   c5 = m0 + m1
            //   c6 = m2 + m3
            //   c7 = m4
            //
            // This satisfies "linear map F^k → F^n" but is not intended to be
            // a realistic code, only a toy example.
            assert_eq!(
                self.n, 8,
                "this encoder is only defined for n = 8 in tests"
            );
            assert_eq!(
                self.k, 5,
                "this encoder is only defined for k = 5 in tests"
            );

            let m0 = message[0].clone();
            let m1 = message[1].clone();
            let m2 = message[2].clone();
            let m3 = message[3].clone();
            let m4 = message[4].clone();

            let c0 = m0.clone();
            let c1 = m1.clone();
            let c2 = m2.clone();
            let c3 = m3.clone();
            let c4 = m4.clone();
            let c5 = m0.clone() + m1.clone();
            let c6 = m2.clone() + m3.clone();
            let c7 = m4.clone();

            vec![c0, c1, c2, c3, c4, c5, c6, c7]
        }

        fn decode(&self, _received: &[FE<F>]) -> Result<Vec<FE<F>>, DecodeError> {
            // Decoding is not needed for these tests.
            Err(DecodeError::NotImplemented)
        }
    }

    // test MDS property (not satisfied in this example)
    impl<F: IsField> IsMDSCode<F> for ExampleNonMDSCode<F> {}

    #[test]
    fn hamming_weight_and_distance_basic() {
        // Vector [0, 1, 0, 2, 0] over F_97
        let v: Vec<FE97> = vec![0, 1, 0, 2, 0]
            .into_iter()
            .map(FE97::from)
            .collect();

        let w: Vec<FE97> = vec![0, 1, 3, 2, 0]
            .into_iter()
            .map(FE97::from)
            .collect();

        // |v|_0 = 2
        assert_eq!(hamming_weight(&v), 2);

        // v and w differ only at index 2 → distance = 1
        let d = hamming_distance(&v, &w);
        assert_eq!(d, 1);

        let rel = relative_hamming_distance(&v, &w);
        assert!(
            (rel - 1.0 / 5.0).abs() < 1e-9,
            "relative distance mismatch"
        );
    }

    #[test]
    fn non_mds_linear_code_properties() {
        // Instantiate a concrete [n=8, k=5, l=3] code over F_97.
        let code: ExampleNonMDSCode<F97> = ExampleNonMDSCode::new(8, 5, 3);

        // Basic parameters.
        assert_eq!(code.length(), 8);
        assert_eq!(code.dimension(), 5);
        assert_eq!(code.minimal_distance(), 3);

        // For [n=8, k=5] the Singleton bound says: d >= n - k + 1 = 4.
        let singleton = code.singleton_bound_distance();
        assert_eq!(singleton, 4);

        // Since l = 3 < 4, this code is *not* MDS.
        assert!(!code.is_mds());

        // Relative minimum distance μ(C) = l / n = 3 / 8.
        let mu = code.relative_min_distance();
        assert!(
            (mu - 3.0 / 8.0).abs() < 1e-9,
            "relative min distance mismatch: {}",
            mu
        );

        // Rate and expansion factor are still computed generically.
        assert!(
            (code.rate() - 5.0 / 8.0).abs() < 1e-9,
            "rate mismatch"
        );
        assert!(
            (code.expansion_factor() - 8.0 / 5.0).abs() < 1e-9,
            "expansion factor mismatch"
        );
    }
}

