use super::is_transcript::IsTranscript;
use core::marker::PhantomData;
use lambdaworks_math::{
    field::{element::FieldElement, traits::HasDefaultTranscript},
    traits::ByteConversion,
};
use rand_chacha::{rand_core::SeedableRng, ChaCha20Rng};
use sha3::{Digest, Keccak256};

pub struct DefaultTranscript<F: HasDefaultTranscript> {
    hasher: Keccak256,
    phantom: PhantomData<F>,
}

impl<F> DefaultTranscript<F>
where
    F: HasDefaultTranscript,
    FieldElement<F>: ByteConversion,
{
    pub fn new(data: &[u8]) -> Self {
        let mut res = Self {
            hasher: Keccak256::new(),
            phantom: PhantomData,
        };
        res.append_bytes(data);
        res
    }

    pub fn sample(&mut self) -> [u8; 32] {
        let mut result_hash = [0_u8; 32];
        result_hash.copy_from_slice(&self.hasher.finalize_reset());
        result_hash.reverse();
        self.hasher.update(result_hash);
        result_hash
    }
}

impl<F> Default for DefaultTranscript<F>
where
    F: HasDefaultTranscript,
    FieldElement<F>: ByteConversion,
{
    fn default() -> Self {
        Self::new(&[])
    }
}

impl<F> IsTranscript<F> for DefaultTranscript<F>
where
    F: HasDefaultTranscript,
    FieldElement<F>: ByteConversion,
{
    fn append_bytes(&mut self, new_bytes: &[u8]) {
        self.hasher.update(new_bytes);
    }

    fn append_field_element(&mut self, element: &FieldElement<F>) {
        self.append_bytes(&element.to_bytes_be());
    }

    fn state(&self) -> [u8; 32] {
        self.hasher.clone().finalize().into()
    }

    fn sample_field_element(&mut self) -> FieldElement<F> {
        let mut rng = <ChaCha20Rng as SeedableRng>::from_seed(self.sample());
        F::get_random_field_element_from_rng(&mut rng)
    }

    fn sample_u64(&mut self, upper_bound: u64) -> u64 {
        u64::from_be_bytes(self.state()[..8].try_into().unwrap()) % upper_bound
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use alloc::vec::Vec;
    use lambdaworks_math::elliptic_curve::short_weierstrass::curves::bls12_381::default_types::FrField;

    #[test]
    fn basic_challenge() {
        // This test demonstrates the basic Fiat-Shamir transform workflow:
        // 1. Append prover commitments to the transcript
        // 2. Sample verifier challenges from the transcript
        // 3. Append more data and sample again
        //
        // The key property: The challenge is a hash of all previously appended data

        let mut transcript = DefaultTranscript::<FrField>::default();

        let point_a: Vec<u8> = vec![0xFF, 0xAB];
        let point_b: Vec<u8> = vec![0xDD, 0x8C, 0x9D];

        // Prover appends commitment data
        transcript.append_bytes(&point_a); // Accumulates: point_a
        transcript.append_bytes(&point_b); // Accumulates: point_a || point_b

        // Verifier samples first challenge (becomes Hash(point_a || point_b))
        let challenge1 = transcript.sample();

        assert_eq!(
            challenge1,
            [
                0x0c, 0x2b, 0xd8, 0xcf, 0x2d, 0x71, 0xe0, 0x0a, 0xce, 0xa3, 0xbd, 0x5d, 0xc7, 0x9f,
                0x4f, 0x93, 0xed, 0x57, 0x42, 0xd0, 0x23, 0xbd, 0x47, 0xc9, 0x04, 0xc2, 0x67, 0x9d,
                0xbc, 0xfa, 0x7c, 0xa7
            ]
        );

        let point_c: Vec<u8> = vec![0xFF, 0xAB];
        let point_d: Vec<u8> = vec![0xDD, 0x8C, 0x9D];

        // After sampling, the transcript state is updated to challenge1
        // Now append more data on top of the new state
        transcript.append_bytes(&point_c); // Accumulates: challenge1 || point_c
        transcript.append_bytes(&point_d); // Accumulates: challenge1 || point_c || point_d

        // Sample second challenge
        let challenge2 = transcript.sample(); // Hash(challenge1 || point_c || point_d)
        assert_eq!(
            challenge2,
            [
                0x81, 0x61, 0x51, 0xc5, 0x7e, 0xcb, 0x45, 0xd5, 0x17, 0x1a, 0x3c, 0x2e, 0x38, 0x04,
                0x5d, 0xfb, 0x3a, 0x3d, 0x33, 0x8a, 0x22, 0xaf, 0xf8, 0x60, 0x85, 0xb9, 0x54, 0x3f,
                0xf8, 0x32, 0x32, 0xbc
            ]
        );
    }

    #[test]
    fn test_transcript_initialization() {
        // Demonstrates different ways to initialize a transcript
        // and how initial data affects the transcript state

        // Method 1: Default initialization (empty transcript)
        let transcript1 = DefaultTranscript::<FrField>::default();
        let state1 = transcript1.state();

        // Method 2: Initialize with public input data
        let public_input = b"public_input_data";
        let transcript2 = DefaultTranscript::<FrField>::new(public_input);
        let state2 = transcript2.state();

        // States should be different
        assert_ne!(state1, state2);

        // Method 3: Same public input produces same state (determinism)
        let transcript3 = DefaultTranscript::<FrField>::new(public_input);
        let state3 = transcript3.state();
        assert_eq!(state2, state3);

        // Method 4: Different public input produces different state
        let different_input = b"different_input";
        let transcript4 = DefaultTranscript::<FrField>::new(different_input);
        let state4 = transcript4.state();
        assert_ne!(state2, state4);
    }

    #[test]
    fn test_state_method() {
        // The state() method returns the current hash state WITHOUT modifying it
        // This is useful for debugging or checkpointing the transcript

        let mut transcript = DefaultTranscript::<FrField>::new(b"initial");

        // Get initial state
        let state1 = transcript.state();

        // Calling state() multiple times returns the same value
        let state1_again = transcript.state();
        assert_eq!(state1, state1_again);

        // Append some data
        transcript.append_bytes(b"more_data");

        // State should change after append
        let state2 = transcript.state();
        assert_ne!(state1, state2);

        // But calling state() again still returns the same value
        let state2_again = transcript.state();
        assert_eq!(state2, state2_again);

        // Sample changes the internal state
        let _ = transcript.sample();
        let state3 = transcript.state();
        assert_ne!(state2, state3);
    }

    #[test]
    fn test_append_field_element() {
        // Demonstrates appending field elements to the transcript
        // Field elements are converted to big-endian bytes before appending

        let mut transcript1 = DefaultTranscript::<FrField>::default();
        let mut transcript2 = DefaultTranscript::<FrField>::default();

        // Create a field element
        let element = FieldElement::<FrField>::from(42_u64);

        // Append as field element
        transcript1.append_field_element(&element);

        // Append the same element as bytes manually
        transcript2.append_bytes(&element.to_bytes_be());

        // Both should produce the same state
        assert_eq!(transcript1.state(), transcript2.state());

        // Verify that different elements produce different states
        let mut transcript3 = DefaultTranscript::<FrField>::default();
        let different_element = FieldElement::<FrField>::from(99_u64);
        transcript3.append_field_element(&different_element);

        assert_ne!(transcript1.state(), transcript3.state());
    }

    #[test]
    fn test_sample_field_element() {
        // Demonstrates sampling random field elements from the transcript
        // Uses ChaCha20 RNG seeded with the transcript's current hash

        let mut transcript = DefaultTranscript::<FrField>::new(b"seed");

        // Sample a field element
        let elem1 = transcript.sample_field_element();

        // Sample another - should be different (with overwhelming probability)
        let elem2 = transcript.sample_field_element();
        assert_ne!(elem1, elem2);

        // Sample a third
        let elem3 = transcript.sample_field_element();
        assert_ne!(elem2, elem3);
        assert_ne!(elem1, elem3);

        // Verify determinism: same sequence of operations produces same elements
        let mut transcript_copy = DefaultTranscript::<FrField>::new(b"seed");
        let elem1_copy = transcript_copy.sample_field_element();
        let elem2_copy = transcript_copy.sample_field_element();
        let elem3_copy = transcript_copy.sample_field_element();

        assert_eq!(elem1, elem1_copy);
        assert_eq!(elem2, elem2_copy);
        assert_eq!(elem3, elem3_copy);
    }

    #[test]
    fn test_sample_u64() {
        // Demonstrates sampling bounded u64 values for query indices
        // The value is always < upper_bound

        let mut transcript = DefaultTranscript::<FrField>::new(b"random_seed");

        // Sample with bound 10 - result should be in [0, 10)
        let sample1 = transcript.sample_u64(10);
        assert!(sample1 < 10);

        // Sample with bound 100
        let sample2 = transcript.sample_u64(100);
        assert!(sample2 < 100);

        // Sample with bound 1000
        let sample3 = transcript.sample_u64(1000);
        assert!(sample3 < 1000);

        // Verify determinism
        let mut transcript_copy = DefaultTranscript::<FrField>::new(b"random_seed");
        assert_eq!(sample1, transcript_copy.sample_u64(10));
        assert_eq!(sample2, transcript_copy.sample_u64(100));
        assert_eq!(sample3, transcript_copy.sample_u64(1000));

        // Note: sample_u64 doesn't update the transcript state like sample() does
        // It uses the current state to derive a value
    }

    #[test]
    fn test_append_order_matters() {
        // Demonstrates that the order of appends affects the final state
        // This is critical for security - different orderings should produce different challenges

        let mut transcript1 = DefaultTranscript::<FrField>::default();
        transcript1.append_bytes(b"first");
        transcript1.append_bytes(b"second");
        let state1 = transcript1.state();

        let mut transcript2 = DefaultTranscript::<FrField>::default();
        transcript2.append_bytes(b"second");
        transcript2.append_bytes(b"first");
        let state2 = transcript2.state();

        // Different order → different state
        assert_ne!(state1, state2);

        // Even with the same total bytes, order matters
        let mut transcript3 = DefaultTranscript::<FrField>::default();
        transcript3.append_bytes(b"firstsecond"); // Combined
        let state3 = transcript3.state();

        // This is also different from the sequential appends
        assert_ne!(state1, state3);
    }

    #[test]
    fn test_sample_updates_state() {
        // Demonstrates how sample() updates the internal transcript state
        // Key insight: sample() does finalize_reset() and then updates with the result

        let mut transcript = DefaultTranscript::<FrField>::new(b"initial");

        let state_before = transcript.state();
        let challenge = transcript.sample();
        let state_after = transcript.state();

        // State changes after sampling
        assert_ne!(state_before, state_after);

        // The new state is the hash of the challenge
        // This creates a chain: state → challenge → new_state
        let mut expected_hasher = Keccak256::new();
        let mut reversed_challenge = challenge;
        reversed_challenge.reverse();
        expected_hasher.update(reversed_challenge);
        let expected_state: [u8; 32] = expected_hasher.finalize().into();

        assert_eq!(state_after, expected_state);
    }

    #[test]
    fn test_multiple_appends_and_samples() {
        // Simulates a multi-round protocol interaction
        // Common pattern in STARK protocols

        let mut transcript = DefaultTranscript::<FrField>::new(b"protocol_id");

        // Round 1: Prover sends commitment
        transcript.append_bytes(b"commitment_round_1");
        let challenge1 = transcript.sample();

        // Round 2: Prover sends another commitment
        transcript.append_bytes(b"commitment_round_2");
        let challenge2 = transcript.sample();

        // Round 3: Prover sends evaluations
        transcript.append_bytes(b"evaluations");
        let challenge3 = transcript.sample();

        // All challenges should be different
        assert_ne!(challenge1, challenge2);
        assert_ne!(challenge2, challenge3);
        assert_ne!(challenge1, challenge3);

        // Verify the entire sequence is deterministic
        let mut transcript_replay = DefaultTranscript::<FrField>::new(b"protocol_id");
        transcript_replay.append_bytes(b"commitment_round_1");
        let challenge1_replay = transcript_replay.sample();
        transcript_replay.append_bytes(b"commitment_round_2");
        let challenge2_replay = transcript_replay.sample();
        transcript_replay.append_bytes(b"evaluations");
        let challenge3_replay = transcript_replay.sample();

        assert_eq!(challenge1, challenge1_replay);
        assert_eq!(challenge2, challenge2_replay);
        assert_eq!(challenge3, challenge3_replay);
    }

    #[test]
    fn test_transcript_independence() {
        // Demonstrates that different transcript instances are independent
        // Operations on one don't affect the other

        let mut transcript1 = DefaultTranscript::<FrField>::new(b"seed1");
        let mut transcript2 = DefaultTranscript::<FrField>::new(b"seed2");

        // Sample from transcript1
        let sample1_from_t1 = transcript1.sample_field_element();
        let sample2_from_t1 = transcript1.sample_field_element();

        // Sample from transcript2
        let sample1_from_t2 = transcript2.sample_field_element();
        let sample2_from_t2 = transcript2.sample_field_element();

        // Samples from different transcripts should be different
        assert_ne!(sample1_from_t1, sample1_from_t2);
        assert_ne!(sample2_from_t1, sample2_from_t2);

        // But the sequence within each transcript is deterministic
        let mut transcript1_copy = DefaultTranscript::<FrField>::new(b"seed1");
        assert_eq!(sample1_from_t1, transcript1_copy.sample_field_element());
        assert_eq!(sample2_from_t1, transcript1_copy.sample_field_element());
    }

    #[test]
    fn test_empty_append() {
        // Tests edge case: appending empty data

        let mut transcript1 = DefaultTranscript::<FrField>::new(b"data");
        let state1 = transcript1.state();

        // Append empty bytes
        transcript1.append_bytes(&[]);
        let state2 = transcript1.state();

        // Keccak256 hasher will still update with empty input
        // So the state should actually remain the same since update(&[]) is a no-op
        assert_eq!(state1, state2);
    }

    #[test]
    fn test_interleaved_operations() {
        // Tests interleaving append and sample operations
        // Common in complex protocols

        let mut transcript = DefaultTranscript::<FrField>::new(b"start");

        transcript.append_bytes(b"data1");
        let elem1 = transcript.sample_field_element();

        transcript.append_bytes(b"data2");
        let idx1 = transcript.sample_u64(1000);

        transcript.append_field_element(&elem1); // Feed sampled element back
        let elem2 = transcript.sample_field_element();

        transcript.append_bytes(b"data3");
        let challenge = transcript.sample();

        // Verify everything is deterministic
        let mut transcript_copy = DefaultTranscript::<FrField>::new(b"start");
        transcript_copy.append_bytes(b"data1");
        let elem1_copy = transcript_copy.sample_field_element();
        assert_eq!(elem1, elem1_copy);

        transcript_copy.append_bytes(b"data2");
        let idx1_copy = transcript_copy.sample_u64(1000);
        assert_eq!(idx1, idx1_copy);

        transcript_copy.append_field_element(&elem1_copy);
        let elem2_copy = transcript_copy.sample_field_element();
        assert_eq!(elem2, elem2_copy);

        transcript_copy.append_bytes(b"data3");
        let challenge_copy = transcript_copy.sample();
        assert_eq!(challenge, challenge_copy);
    }
}
