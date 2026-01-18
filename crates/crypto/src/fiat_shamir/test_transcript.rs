use super::is_transcript::IsTranscript;
use lambdaworks_math::field::{element::FieldElement, traits::IsField};

/// A deterministic transcript that ALWAYS returns predictable constant values.
///
/// # Purpose
/// This transcript is designed exclusively for **testing purposes** where you need
/// deterministic, reproducible behavior without cryptographic randomness.
///
/// # Behavior
/// - `append_field_element()` and `append_bytes()`: Accept data but do nothing (no-op)
/// - `state()`: Always returns `[1; 32]` (constant state)
/// - `sample_field_element()`: Always returns `FieldElement::one()` (constant field element)
/// - `sample_u64()`: Always returns `0` (constant u64)
///
/// # Warning
/// **NEVER USE THIS IN PRODUCTION!** This transcript provides zero security:
/// - All challenges are predictable
/// - The Fiat-Shamir transform becomes completely insecure
/// - Any protocol using this will be trivially forgeable
///
/// # Use Cases
/// - Unit tests where you need consistent outputs across runs
/// - Integration tests that don't require cryptographic security
/// - Debugging and development where determinism is more important than security
/// - Benchmarking where you want to isolate performance from randomness
///
/// # Example
/// ```
/// use lambdaworks_crypto::fiat_shamir::test_transcript::TestTranscript;
/// use lambdaworks_crypto::fiat_shamir::is_transcript::IsTranscript;
/// use lambdaworks_math::field::fields::u64_prime_field::U64PrimeField;
/// use lambdaworks_math::field::element::FieldElement;
///
/// type F = U64PrimeField<17>;
///
/// let mut transcript = TestTranscript::<F>::new();
///
/// // Append operations are no-ops
/// transcript.append_bytes(&[1, 2, 3]);
/// transcript.append_field_element(&FieldElement::from(42));
///
/// // Always returns 1 (one)
/// assert_eq!(transcript.sample_field_element(), FieldElement::one());
/// assert_eq!(transcript.sample_field_element(), FieldElement::one());
///
/// // Always returns 0
/// assert_eq!(transcript.sample_u64(100), 0);
/// assert_eq!(transcript.sample_u64(1000), 0);
/// ```
pub struct TestTranscript<F: IsField> {
    // Phantom data to carry the field type parameter
    _phantom: std::marker::PhantomData<F>,
}

impl<F: IsField> IsTranscript<F> for TestTranscript<F> {
    /// No-op: Accepts field element but doesn't update state
    fn append_field_element(&mut self, _element: &FieldElement<F>) {
        // Intentionally does nothing - deterministic transcript ignores inputs
    }

    /// No-op: Accepts bytes but doesn't update state
    fn append_bytes(&mut self, _new_bytes: &[u8]) {
        // Intentionally does nothing - deterministic transcript ignores inputs
    }

    /// Always returns the same constant state [1; 32]
    fn state(&self) -> [u8; 32] {
        [1; 32]
    }

    /// Always returns FieldElement::one() for complete determinism
    ///
    /// In a real transcript, this would be a random field element.
    /// For testing, we always return 1 (multiplicative identity).
    fn sample_field_element(&mut self) -> FieldElement<F> {
        FieldElement::one()
    }

    /// Always returns 0, regardless of upper_bound
    ///
    /// In a real transcript, this would be a random value in [0, upper_bound).
    /// For testing, we always return 0 (first possible index).
    fn sample_u64(&mut self, _upper_bound: u64) -> u64 {
        0
    }
}

impl<F: IsField> Default for TestTranscript<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: IsField> TestTranscript<F> {
    /// Creates a new deterministic test transcript
    pub fn new() -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lambdaworks_math::field::fields::u64_prime_field::U64PrimeField;

    type F17 = U64PrimeField<17>;

    #[test]
    fn test_deterministic_field_element_sampling() {
        // Verify that sample_field_element() always returns the same value
        let mut transcript = TestTranscript::<F17>::new();

        let sample1 = transcript.sample_field_element();
        let sample2 = transcript.sample_field_element();
        let sample3 = transcript.sample_field_element();

        // All samples should be identical (always 1)
        assert_eq!(sample1, FieldElement::one());
        assert_eq!(sample2, FieldElement::one());
        assert_eq!(sample3, FieldElement::one());
    }

    #[test]
    fn test_deterministic_u64_sampling() {
        // Verify that sample_u64() always returns 0 regardless of bound
        let mut transcript = TestTranscript::<F17>::new();

        assert_eq!(transcript.sample_u64(10), 0);
        assert_eq!(transcript.sample_u64(100), 0);
        assert_eq!(transcript.sample_u64(1_000_000), 0);
    }

    #[test]
    fn test_append_operations_are_noop() {
        // Verify that append operations don't affect state
        let mut transcript = TestTranscript::<F17>::new();

        let state_before = transcript.state();

        // Append various data
        transcript.append_bytes(&[1, 2, 3, 4, 5]);
        transcript.append_field_element(&FieldElement::from(42));
        transcript.append_bytes(&[0xff; 100]);

        let state_after = transcript.state();

        // State should be unchanged
        assert_eq!(state_before, state_after);
        assert_eq!(state_after, [1; 32]);
    }

    #[test]
    fn test_state_is_constant() {
        // Verify state() always returns [1; 32]
        let transcript1 = TestTranscript::<F17>::new();
        let transcript2 = TestTranscript::<F17>::new();

        assert_eq!(transcript1.state(), [1; 32]);
        assert_eq!(transcript2.state(), [1; 32]);
        assert_eq!(transcript1.state(), transcript2.state());
    }

    #[test]
    fn test_multiple_transcripts_behave_identically() {
        // Verify that different transcript instances behave the same way
        let mut transcript1 = TestTranscript::<F17>::new();
        let mut transcript2 = TestTranscript::<F17>::new();

        // Different operations on both
        transcript1.append_bytes(&[1, 2, 3]);
        transcript2.append_bytes(&[99, 88, 77]);

        // Should still produce identical outputs
        assert_eq!(
            transcript1.sample_field_element(),
            transcript2.sample_field_element()
        );
        assert_eq!(transcript1.sample_u64(50), transcript2.sample_u64(50));
        assert_eq!(transcript1.state(), transcript2.state());
    }

    #[test]
    fn test_works_with_different_field_types() {
        // Verify TestTranscript works with different field types
        type F13 = U64PrimeField<13>;
        type F97 = U64PrimeField<97>;

        let mut transcript_f13 = TestTranscript::<F13>::new();
        let mut transcript_f97 = TestTranscript::<F97>::new();

        // Both should return 1 in their respective fields
        assert_eq!(
            transcript_f13.sample_field_element(),
            FieldElement::<F13>::one()
        );
        assert_eq!(
            transcript_f97.sample_field_element(),
            FieldElement::<F97>::one()
        );

        // Both should return 0 for u64
        assert_eq!(transcript_f13.sample_u64(100), 0);
        assert_eq!(transcript_f97.sample_u64(100), 0);
    }
}
