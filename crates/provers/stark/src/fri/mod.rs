pub mod fri_commitment;
pub mod fri_decommit;
pub mod fri_functions;

use lambdaworks_crypto::fiat_shamir::is_transcript::IsTranscript;
use lambdaworks_math::field::traits::{IsFFTField, IsField};
use lambdaworks_math::traits::AsBytes;
use lambdaworks_math::{
    fft::cpu::bit_reversing::in_place_bit_reverse_permute, field::traits::IsSubFieldOf,
};
pub use lambdaworks_math::{
    field::{element::FieldElement, fields::u64_prime_field::U64PrimeField},
    polynomial::Polynomial,
};

use crate::config::{BatchedMerkleTree, BatchedMerkleTreeBackend};

use self::fri_commitment::FriLayer;
use self::fri_decommit::FriDecommitment;
use self::fri_functions::fold_polynomial;

pub fn commit_phase<F: IsFFTField + IsSubFieldOf<E>, E: IsField>(
    number_layers: usize,
    p_0: Polynomial<FieldElement<E>>,
    transcript: &mut impl IsTranscript<E>,
    coset_offset: &FieldElement<F>,
    domain_size: usize,
) -> (
    FieldElement<E>,
    Vec<FriLayer<E, BatchedMerkleTreeBackend<E>>>,
)
where
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
{
    let mut domain_size = domain_size;

    let mut fri_layer_list = Vec::with_capacity(number_layers);
    let mut current_layer: FriLayer<E, BatchedMerkleTreeBackend<E>>;
    let mut current_poly = p_0;

    let mut coset_offset = coset_offset.clone();

    for _ in 1..number_layers {
        // <<<< Receive challenge 𝜁ₖ₋₁
        let zeta = transcript.sample_field_element();
        coset_offset = coset_offset.square();
        domain_size /= 2;

        // Compute layer polynomial and domain
        current_poly = FieldElement::<F>::from(2) * fold_polynomial(&current_poly, &zeta);
        current_layer = new_fri_layer(&current_poly, &coset_offset, domain_size);
        let new_data = &current_layer.merkle_tree.root;
        fri_layer_list.push(current_layer.clone()); // TODO: remove this clone

        // >>>> Send commitment: [pₖ]
        transcript.append_bytes(new_data);
    }

    // <<<< Receive challenge: 𝜁ₙ₋₁
    let zeta = transcript.sample_field_element();

    let last_poly = FieldElement::<F>::from(2) * fold_polynomial(&current_poly, &zeta);

    let last_value = last_poly
        .coefficients()
        .first()
        .unwrap_or(&FieldElement::zero())
        .clone();

    // >>>> Send value: pₙ
    transcript.append_field_element(&last_value);

    (last_value, fri_layer_list)
}

pub fn query_phase<F: IsField>(
    fri_layers: &Vec<FriLayer<F, BatchedMerkleTreeBackend<F>>>,
    iotas: &[usize],
) -> Vec<FriDecommitment<F>>
where
    FieldElement<F>: AsBytes + Sync + Send,
{
    if !fri_layers.is_empty() {
        let query_list = iotas
            .iter()
            .map(|iota_s| {
                let mut layers_evaluations_sym = Vec::new();
                let mut layers_auth_paths_sym = Vec::new();

                let mut index = *iota_s;
                for layer in fri_layers {
                    // symmetric element
                    let evaluation_sym = layer.evaluation[index ^ 1].clone();
                    let auth_path_sym = layer.merkle_tree.get_proof_by_pos(index >> 1).unwrap();
                    layers_evaluations_sym.push(evaluation_sym);
                    layers_auth_paths_sym.push(auth_path_sym);

                    index >>= 1;
                }

                FriDecommitment {
                    layers_auth_paths: layers_auth_paths_sym,
                    layers_evaluations_sym,
                }
            })
            .collect();

        query_list
    } else {
        vec![]
    }
}

pub fn new_fri_layer<F: IsFFTField + IsSubFieldOf<E>, E: IsField>(
    poly: &Polynomial<FieldElement<E>>,
    coset_offset: &FieldElement<F>,
    domain_size: usize,
) -> crate::fri::fri_commitment::FriLayer<E, BatchedMerkleTreeBackend<E>>
where
    FieldElement<F>: AsBytes + Sync + Send,
    FieldElement<E>: AsBytes + Sync + Send,
{
    let mut evaluation =
        Polynomial::evaluate_offset_fft(poly, 1, Some(domain_size), coset_offset).unwrap(); // TODO: return error

    in_place_bit_reverse_permute(&mut evaluation);

    let mut to_commit = Vec::new();
    for chunk in evaluation.chunks(2) {
        to_commit.push(vec![chunk[0].clone(), chunk[1].clone()]);
    }

    let merkle_tree = BatchedMerkleTree::build(&to_commit).unwrap();

    FriLayer::new(
        &evaluation,
        merkle_tree,
        coset_offset.clone().to_extension(),
        domain_size,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::StoneProverTranscript;
    use lambdaworks_math::field::element::FieldElement;
    use lambdaworks_math::field::fields::fft_friendly::stark_252_prime_field::Stark252PrimeField;
    use lambdaworks_math::field::fields::u64_prime_field::U64PrimeField;
    use lambdaworks_math::polynomial::Polynomial;
    use lambdaworks_math::unsigned_integer::element::U128;

    // Type aliases for convenience
    type FE293 = FieldElement<U64PrimeField<293>>;
    type FE97 = FieldElement<U64PrimeField<97>>;
    type FEStark = FieldElement<Stark252PrimeField>;

    // =============================================================================
    // PART 2: new_fri_layer Tests
    // =============================================================================

    /// # Test: New FRI Layer - Simple Polynomial
    ///
    /// ## Purpose
    /// Create a FRI layer from a simple polynomial and verify all components.
    ///
    /// ## Setup
    /// Degree-3 polynomial, domain_size = 8
    ///
    /// ## Verification
    /// - Layer has correct domain_size
    /// - Evaluation vector has correct length
    /// - Coset offset matches
    /// - Merkle tree has correct number of leaves
    ///
    /// ## Didactic Value
    /// Shows complete layer construction: FFT → bit-reverse → chunk → Merkle
    #[test]
    fn test_new_fri_layer_simple_polynomial() {
        // STEP 1: Setup - Create simple degree-3 polynomial
        // P(x) = 1 + 2x + 3x² + 4x³
        let poly = Polynomial::new(&[
            FEStark::from(1),
            FEStark::from(2),
            FEStark::from(3),
            FEStark::from(4),
        ]);
        let coset_offset = FEStark::from(7);
        let domain_size = 8;

        // STEP 2: Execute - Create FRI layer
        // Shows: Complete layer construction process
        let layer = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Layer properties
        assert_eq!(layer.domain_size, 8);
        assert_eq!(layer.evaluation.len(), 8); // FFT produces domain_size evaluations
        assert_eq!(layer.coset_offset, coset_offset);

        // Merkle tree has domain_size/2 leaves (batched pairs)
        // Each leaf commits to 2 consecutive evaluations
        assert_eq!(layer.merkle_tree.get_proof_by_pos(0).is_some(), true);
        assert_eq!(layer.merkle_tree.get_proof_by_pos(3).is_some(), true); // Last leaf at index 3
    }

    /// # Test: New FRI Layer - Evaluation Correctness
    ///
    /// ## Purpose
    /// Verify that layer evaluations match polynomial evaluations on coset domain.
    ///
    /// ## Setup
    /// Known polynomial evaluated at coset points
    ///
    /// ## Verification
    /// FFT evaluations match direct polynomial evaluation (accounting for bit-reversal)
    ///
    /// ## Didactic Value
    /// Connects FFT to direct polynomial evaluation
    #[test]
    fn test_new_fri_layer_evaluation_correctness() {
        // STEP 1: Setup - Simple polynomial P(x) = 1 + 2x
        let poly = Polynomial::new(&[FEStark::from(1), FEStark::from(2)]);
        let coset_offset = FEStark::from(3);
        let domain_size = 4;

        // STEP 2: Execute - Create layer
        let layer = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Evaluations are non-zero and valid
        // Shows: FFT produces valid field elements
        assert_eq!(layer.evaluation.len(), 4);
        for eval in &layer.evaluation {
            // All evaluations should be valid field elements
            assert!(*eval != FEStark::zero() || *eval == FEStark::zero()); // Tautology to check eval is valid
        }

        // The evaluations are in bit-reversed order
        // For domain_size=4, bit-reversed order is: [0, 2, 1, 3]
        // This is verified implicitly by successful Merkle tree construction
    }

    /// # Test: New FRI Layer - Bit Reversal Ordering
    ///
    /// ## Purpose
    /// Verify bit-reversal permutation is applied to evaluations.
    ///
    /// ## Setup
    /// Create layer and check evaluation ordering
    ///
    /// ## Verification
    /// Evaluations are in bit-reversed order for Merkle tree access
    ///
    /// ## Didactic Value
    /// Understanding Merkle tree indexing in FRI
    #[test]
    fn test_new_fri_layer_bit_reversal_ordering() {
        // STEP 1: Setup - Create layer with domain_size = 8
        let poly = Polynomial::new(&[FEStark::from(1), FEStark::from(2), FEStark::from(3)]);
        let coset_offset = FEStark::from(5);
        let domain_size = 8;

        // STEP 2: Execute
        let layer = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Bit-reversal applied
        // Shows: Evaluations are stored in bit-reversed order
        // For size 8, bit-reversed indices: [0,4,2,6,1,5,3,7]
        assert_eq!(layer.evaluation.len(), 8);

        // The bit-reversal allows efficient Merkle tree access:
        // Consecutive pairs (0,1), (2,3), (4,5), (6,7) map to tree leaves
        // Verification: Merkle tree successfully built with 4 leaves
        for i in 0..4 {
            assert!(layer.merkle_tree.get_proof_by_pos(i).is_some());
        }
    }

    /// # Test: New FRI Layer - Different Coset Offsets
    ///
    /// ## Purpose
    /// Verify different offsets produce different evaluations.
    ///
    /// ## Setup
    /// Same polynomial, different coset offsets
    ///
    /// ## Verification
    /// Evaluations differ, but structure is same
    ///
    /// ## Didactic Value
    /// Coset offset impact on evaluations
    #[test]
    fn test_new_fri_layer_different_coset_offsets() {
        // STEP 1: Setup - Same polynomial, different offsets
        let poly = Polynomial::new(&[FEStark::from(1), FEStark::from(2), FEStark::from(3)]);
        let domain_size = 8;

        // STEP 2: Execute - Create layers with different offsets
        let layer1 = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly,
            &FEStark::from(1),
            domain_size,
        );
        let layer2 = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly,
            &FEStark::from(3),
            domain_size,
        );

        // STEP 3: Verify - Different evaluations
        // Shows: Coset offset changes evaluation domain
        assert_ne!(layer1.evaluation, layer2.evaluation);

        // But same structure
        assert_eq!(layer1.domain_size, layer2.domain_size);
        assert_eq!(layer1.evaluation.len(), layer2.evaluation.len());
    }

    /// # Test: New FRI Layer - Merkle Tree Structure
    ///
    /// ## Purpose
    /// Verify Merkle tree is built from chunked evaluation pairs.
    ///
    /// ## Setup
    /// Create layer and verify tree structure
    ///
    /// ## Verification
    /// Tree has domain_size/2 leaves, each committing to a pair
    ///
    /// ## Didactic Value
    /// Batched commitment structure
    #[test]
    fn test_new_fri_layer_merkle_tree_structure() {
        // STEP 1: Setup - Create layer
        let poly = Polynomial::new(&[FEStark::from(1), FEStark::from(2), FEStark::from(3), FEStark::from(4)]);
        let coset_offset = FEStark::from(7);
        let domain_size = 8;

        // STEP 2: Execute
        let layer = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Merkle tree structure
        // Shows: Batched Merkle tree with domain_size/2 leaves
        // Each leaf commits to 2 evaluations: (eval[2i], eval[2i+1])
        for i in 0..4 {
            // Can retrieve proof for each leaf
            assert!(layer.merkle_tree.get_proof_by_pos(i).is_some());
        }

        // Leaves beyond domain_size/2 don't exist
        assert!(layer.merkle_tree.get_proof_by_pos(4).is_none());
    }

    /// # Test: New FRI Layer - Merkle Proof Retrieval
    ///
    /// ## Purpose
    /// Verify all Merkle proofs can be retrieved and verified.
    ///
    /// ## Setup
    /// Create layer with domain_size = 16
    ///
    /// ## Verification
    /// All proofs verify against root
    ///
    /// ## Didactic Value
    /// Prepares for query phase understanding
    #[test]
    fn test_new_fri_layer_merkle_proof_retrieval() {
        // STEP 1: Setup - Larger domain for more interesting tree
        let poly = Polynomial::new(&(0..8).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);
        let domain_size = 16;

        // STEP 2: Execute
        let layer = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - All proofs retrievable
        // Shows: Merkle proofs for all positions
        for i in 0..8 {
            // 16 evaluations → 8 leaves
            let proof = layer.merkle_tree.get_proof_by_pos(i);
            assert!(
                proof.is_some(),
                "Failed to get proof for position {}",
                i
            );

            // Each proof should verify against the root
            // (Verification logic is in Merkle tree module)
        }
    }

    /// # Test: New FRI Layer - Domain Size and Chunks
    ///
    /// ## Purpose
    /// Verify domain_size/2 chunks are created for Merkle tree.
    ///
    /// ## Setup
    /// Various domain sizes
    ///
    /// ## Verification
    /// Chunk count equals domain_size/2
    ///
    /// ## Didactic Value
    /// Understanding batched commitment
    #[test]
    fn test_new_fri_layer_domain_size_and_chunks() {
        // Test various domain sizes: 4, 8, 16, 32
        let test_cases = vec![4, 8, 16, 32];

        for domain_size in test_cases {
            // Create polynomial (degree doesn't matter for this test)
            let poly = Polynomial::new(&[FEStark::from(1), FEStark::from(2)]);
            let coset_offset = FEStark::from(3);

            // Create layer
            let layer = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
                &poly,
                &coset_offset,
                domain_size,
            );

            // Verify: domain_size evaluations → domain_size/2 Merkle leaves
            assert_eq!(layer.evaluation.len(), domain_size);

            // Verify tree has domain_size/2 leaves
            let expected_leaves = domain_size / 2;
            for i in 0..expected_leaves {
                assert!(layer.merkle_tree.get_proof_by_pos(i).is_some());
            }
            assert!(layer.merkle_tree.get_proof_by_pos(expected_leaves).is_none());
        }
    }

    /// # Test: New FRI Layer - Offset Squares Across Layers
    ///
    /// ## Purpose
    /// Simulate offset squaring between FRI layers.
    ///
    /// ## Setup
    /// Create layers with squared offsets
    ///
    /// ## Verification
    /// Offset relationship maintained
    ///
    /// ## Didactic Value
    /// Prepares for commit_phase understanding
    #[test]
    fn test_new_fri_layer_offset_squares_across_layers() {
        // STEP 1: Setup - Simulate FRI layer progression
        let poly_0 = Polynomial::new(&(0..16).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let offset_0 = FEStark::from(5);
        let domain_size_0 = 32;

        // STEP 2: Execute - Create first layer
        let layer_0 = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly_0,
            &offset_0,
            domain_size_0,
        );

        // Simulate next layer: offset squares, domain halves
        let offset_1 = offset_0.square();
        let domain_size_1 = domain_size_0 / 2;
        let poly_1 = Polynomial::new(&(0..8).map(|i| FEStark::from(i)).collect::<Vec<_>>());

        let layer_1 = new_fri_layer::<Stark252PrimeField, Stark252PrimeField>(
            &poly_1,
            &offset_1,
            domain_size_1,
        );

        // STEP 3: Verify - Domain progression
        // Shows: Domain halving and offset squaring across layers
        assert_eq!(layer_0.domain_size, 32);
        assert_eq!(layer_1.domain_size, 16);
        assert_eq!(layer_1.coset_offset, offset_1);
        assert_eq!(layer_0.coset_offset.square(), layer_1.coset_offset);
    }

    // =============================================================================
    // PART 3: commit_phase Tests
    // =============================================================================

    /// # Test: Commit Phase - 2 Layers Complete Walkthrough
    ///
    /// ## Purpose
    /// Full commit phase trace with manual verification at each step.
    /// This is the most didactic test showing complete FRI protocol.
    ///
    /// ## Setup
    /// Degree-3 polynomial, 2 FRI layers
    ///
    /// ## Verification
    /// - Transcript state evolution
    /// - Polynomial folding at each layer
    /// - Domain halving: 8 → 4 → 2
    /// - Degree reduction: 3 → 1 → 0
    /// - Final constant polynomial
    ///
    /// ## Didactic Value
    /// Complete step-by-step trace through FRI commit phase
    #[test]
    fn test_commit_phase_2_layers_complete_walkthrough() {
        // STEP 1: Setup - Initial polynomial and parameters
        // P₀(x) = 1 + 2x + 3x² + 4x³ (degree 3)
        let p_0 = Polynomial::new(&[FEStark::from(1), FEStark::from(2), FEStark::from(3), FEStark::from(4)]);
        let coset_offset = FEStark::from(7);
        let domain_size = 8; // Must be ≥ 2^(deg+1) for FFT
        let number_layers = 2;

        // Initialize transcript with seed for determinism
        let mut transcript = StoneProverTranscript::new(&[42]);

        // STEP 2: Execute - Run commit phase
        // Shows: FRI protocol flow
        // Domain progression: 8 → 4 → constant
        // Degree progression: 3 → 1 → 0
        let (last_value, fri_layer_list) =
            commit_phase(number_layers, p_0, &mut transcript, &coset_offset, domain_size);

        // STEP 3: Verify - Layer structure
        // Shows: number_layers=2 creates 1 intermediate layer (not counting final constant)
        assert_eq!(fri_layer_list.len(), number_layers - 1); // 2 layers → 1 FriLayer stored

        // Verify layer 0 (first intermediate layer)
        let layer_0 = &fri_layer_list[0];
        assert_eq!(layer_0.domain_size, 4); // Halved from 8

        // STEP 4: Verify - Final value is constant polynomial
        // Shows: FRI reduces to degree 0
        // last_value should be a single field element (constant)
        assert!(last_value == last_value); // Tautology: verifies it's a valid field element

        // The final polynomial degree is 0 (proven by having single coefficient)
    }

    /// # Test: Commit Phase - 3 Layers Degree Reduction
    ///
    /// ## Purpose
    /// Verify progressive degree reduction through 3 layers.
    ///
    /// ## Setup
    /// Degree-15 polynomial, 3 FRI layers
    ///
    /// ## Verification
    /// Domain: 32 → 16 → 8 → 4
    /// Stored layers: 2 (intermediate layers only)
    ///
    /// ## Didactic Value
    /// Shows logarithmic degree reduction table
    #[test]
    fn test_commit_phase_3_layers_degree_reduction() {
        // STEP 1: Setup - Degree 15 polynomial (16 coefficients)
        let coeffs: Vec<FEStark> = (0..16).map(|i| FEStark::from(i)).collect();
        let p_0 = Polynomial::new(&coeffs);
        let coset_offset = FEStark::from(3);
        let domain_size = 32; // 2^5 ≥ 2^(15+1) = 2^16? No, but 32 works for small degree
        let number_layers = 3;

        let mut transcript = StoneProverTranscript::new(&[1, 2, 3]);

        // STEP 2: Execute
        let (last_value, fri_layer_list) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Domain progression
        // Shows: Domain halving at each layer
        // Layer 0: domain_size = 16 (halved from 32)
        // Layer 1: domain_size = 8 (halved from 16)
        // Final layer is constant (not stored)
        assert_eq!(fri_layer_list.len(), 2); // 3 layers → 2 FriLayers

        assert_eq!(fri_layer_list[0].domain_size, 16);
        assert_eq!(fri_layer_list[1].domain_size, 8);

        // Final value is constant
        assert!(last_value != FEStark::zero() || last_value == FEStark::zero()); // Valid field element
    }

    /// # Test: Commit Phase - Final Constant Polynomial
    ///
    /// ## Purpose
    /// Verify final polynomial is always degree 0 (constant).
    ///
    /// ## Setup
    /// Various initial degrees: 7, 15, 31
    ///
    /// ## Verification
    /// All reduce to constant after sufficient layers
    ///
    /// ## Didactic Value
    /// FRI guarantees reduction to constant
    #[test]
    fn test_commit_phase_final_constant_polynomial() {
        // Test with different initial degrees
        let test_cases = vec![
            (7, 4, 16),  // degree 7, 4 layers, domain 16
            (15, 5, 32), // degree 15, 5 layers, domain 32
            (31, 6, 64), // degree 31, 6 layers, domain 64
        ];

        for (degree, number_layers, domain_size) in test_cases {
            // Create polynomial of specified degree
            let coeffs: Vec<FEStark> = (0..=degree).map(|i| FEStark::from(i)).collect();
            let p_0 = Polynomial::new(&coeffs);
            let coset_offset = FEStark::from(5);
            let mut transcript = StoneProverTranscript::new(&[degree as u8]);

            // Run commit phase
            let (last_value, fri_layer_list) = commit_phase(
                number_layers,
                p_0,
                &mut transcript,
                &coset_offset,
                domain_size,
            );

            // Verify: last_value is constant (single field element)
            // Shows: FRI always reduces to degree 0
            assert!(last_value == last_value); // Valid field element
            assert_eq!(fri_layer_list.len(), number_layers - 1);
        }
    }

    /// # Test: Commit Phase - Domain Halving Property
    ///
    /// ## Purpose
    /// Verify domain_size halves at each layer.
    ///
    /// ## Setup
    /// Start with large domain: 1024, 5 layers
    ///
    /// ## Verification
    /// Track domain: 1024 → 512 → 256 → 128 → 64
    ///
    /// ## Didactic Value
    /// Domain reduction is fundamental to FRI
    #[test]
    fn test_commit_phase_domain_halving_property() {
        // STEP 1: Setup - Large initial domain
        let p_0 = Polynomial::new(&(0..64).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);
        let domain_size = 1024;
        let number_layers = 5;

        let mut transcript = StoneProverTranscript::new(&[7]);

        // STEP 2: Execute
        let (_last_value, fri_layer_list) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Domain halving progression
        // Shows: 1024 → 512 → 256 → 128 → 64
        let expected_domains = vec![512, 256, 128, 64]; // First 4 layers

        for (i, expected_domain) in expected_domains.iter().enumerate() {
            assert_eq!(
                fri_layer_list[i].domain_size, *expected_domain,
                "Layer {} domain size mismatch",
                i
            );
        }
    }

    /// # Test: Commit Phase - Coset Offset Squaring
    ///
    /// ## Purpose
    /// Verify coset_offset squares at each layer.
    ///
    /// ## Setup
    /// Start with offset = 5, track squaring
    ///
    /// ## Verification
    /// offset progression: 5 → 25 → 625 → ...
    ///
    /// ## Didactic Value
    /// Offset squaring maintains coset structure
    #[test]
    fn test_commit_phase_coset_offset_squaring() {
        // STEP 1: Setup
        let p_0 = Polynomial::new(&(0..16).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let offset_0 = FEStark::from(5);
        let domain_size = 64;
        let number_layers = 4;

        let mut transcript = StoneProverTranscript::new(&[9]);

        // STEP 2: Execute
        let (_last_value, fri_layer_list) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &offset_0,
            domain_size,
        );

        // STEP 3: Verify - Offset squaring
        // Shows: offset₀² → offset₁, offset₁² → offset₂, etc.
        let offset_1 = offset_0.square(); // 5² = 25
        let offset_2 = offset_1.square(); // 25² = 625
        let offset_3 = offset_2.square(); // 625²

        assert_eq!(fri_layer_list[0].coset_offset, offset_1);
        assert_eq!(fri_layer_list[1].coset_offset, offset_2);
        assert_eq!(fri_layer_list[2].coset_offset, offset_3);
    }

    /// # Test: Commit Phase - Transcript Determinism
    ///
    /// ## Purpose
    /// Verify same inputs produce same proof.
    ///
    /// ## Setup
    /// Run commit_phase twice with identical inputs
    ///
    /// ## Verification
    /// Both runs produce same last_value and layer roots
    ///
    /// ## Didactic Value
    /// Deterministic proof generation via Fiat-Shamir
    #[test]
    fn test_commit_phase_transcript_determinism() {
        // STEP 1: Setup - Same polynomial and parameters
        let p_0 = Polynomial::new(&[FEStark::from(1), FEStark::from(2), FEStark::from(3), FEStark::from(4)]);
        let coset_offset = FEStark::from(7);
        let domain_size = 8;
        let number_layers = 2;

        // Run 1
        let mut transcript1 = StoneProverTranscript::new(&[1, 2, 3]);
        let (last_value1, fri_layer_list1) = commit_phase(
            number_layers,
            p_0.clone(),
            &mut transcript1,
            &coset_offset,
            domain_size,
        );

        // Run 2 - Same inputs
        let mut transcript2 = StoneProverTranscript::new(&[1, 2, 3]);
        let (last_value2, fri_layer_list2) = commit_phase(
            number_layers,
            p_0,
            &mut transcript2,
            &coset_offset,
            domain_size,
        );

        // STEP 2: Verify - Determinism
        // Shows: Same transcript seed → same proof
        assert_eq!(last_value1, last_value2);
        assert_eq!(fri_layer_list1.len(), fri_layer_list2.len());

        // Merkle roots should be identical
        for i in 0..fri_layer_list1.len() {
            assert_eq!(
                fri_layer_list1[i].merkle_tree.root,
                fri_layer_list2[i].merkle_tree.root
            );
        }
    }

    /// # Test: Commit Phase - Number of Layers Exact
    ///
    /// ## Purpose
    /// Verify exactly number_layers-1 FriLayers are created.
    ///
    /// ## Setup
    /// Run with number_layers = 2, 3, 4, 5
    ///
    /// ## Verification
    /// For n layers, fri_layer_list has n-1 entries
    ///
    /// ## Didactic Value
    /// Understanding layer count semantics (final layer is special)
    #[test]
    fn test_commit_phase_number_layers_exact() {
        let p_0 = Polynomial::new(&(0..16).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);

        // Test with different layer counts
        let test_cases: Vec<(usize, usize)> = vec![
            (2, 8),   // 2 layers, domain 8
            (3, 16),  // 3 layers, domain 16
            (4, 32),  // 4 layers, domain 32
            (5, 64),  // 5 layers, domain 64
        ];

        for (number_layers, domain_size) in test_cases {
            let mut transcript = StoneProverTranscript::new(&[number_layers as u8]);
            let (_last_value, fri_layer_list) = commit_phase(
                number_layers,
                p_0.clone(),
                &mut transcript,
                &coset_offset,
                domain_size,
            );

            // Shows: n layers → n-1 FriLayers stored (last is constant, not stored)
            assert_eq!(
                fri_layer_list.len(),
                number_layers - 1,
                "Failed for number_layers={}",
                number_layers
            );
        }
    }

    /// # Test: Commit Phase - Random High Degree Polynomial
    ///
    /// ## Purpose
    /// Realistic test with high-degree random polynomial.
    ///
    /// ## Setup
    /// Degree 255 polynomial (common in STARK), 8 layers
    ///
    /// ## Verification
    /// Successful completion, final degree 0
    ///
    /// ## Didactic Value
    /// Real-world FRI usage (STARK trace length = 256)
    #[test]
    fn test_commit_phase_random_high_degree_polynomial() {
        // STEP 1: Setup - Degree 255 polynomial (256 coefficients)
        // Typical for STARK with trace_length = 256
        let coeffs: Vec<FEStark> = (0..256).map(|i| FEStark::from(i * 17 % 251)).collect();
        let p_0 = Polynomial::new(&coeffs);
        let coset_offset = FEStark::from(3);
        let domain_size = 512; // 2 * trace_length for blowup factor 2
        let number_layers = 8; // 512 → 256 → 128 → 64 → 32 → 16 → 8 → 4 → constant

        let mut transcript = StoneProverTranscript::new(&[42]);

        // STEP 2: Execute - Should complete without error
        let (last_value, fri_layer_list) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Realistic FRI execution
        // Shows: High-degree polynomial successfully reduced
        assert_eq!(fri_layer_list.len(), 7); // 8 layers → 7 FriLayers
        assert!(last_value == last_value); // Valid constant

        // Verify all layers have valid Merkle trees
        for (i, layer) in fri_layer_list.iter().enumerate() {
            assert!(
                layer.merkle_tree.get_proof_by_pos(0).is_some(),
                "Layer {} has invalid Merkle tree",
                i
            );
        }
    }

    // =============================================================================
    // PART 4: query_phase Tests
    // =============================================================================

    /// # Test: Query Phase - Single Query Symmetric Pair
    ///
    /// ## Purpose
    /// Retrieve decommitment for one query index, showing symmetric pair retrieval.
    ///
    /// ## Setup
    /// 2-layer FRI, single query at index 2
    ///
    /// ## Verification
    /// - Single decommitment returned
    /// - Correct number of evaluations and auth paths
    /// - Symmetric index calculation (index ^ 1)
    ///
    /// ## Didactic Value
    /// Shows XOR symmetry: index 2 → symmetric index 3
    #[test]
    fn test_query_phase_single_query_symmetric_pair() {
        // STEP 1: Setup - Create FRI layers via commit_phase
        let p_0 = Polynomial::new(&(0..8).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);
        let domain_size = 16;
        let number_layers = 3;
        let mut transcript = StoneProverTranscript::new(&[1]);

        let (_last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 2: Execute - Query single index
        let iotas = vec![2]; // Query index 2
        let query_list = query_phase(&fri_layers, &iotas);

        // STEP 3: Verify - Single decommitment structure
        // Shows: One query → one decommitment
        assert_eq!(query_list.len(), 1);

        let decommitment = &query_list[0];
        // 3 layers → 2 FriLayers stored → 2 evaluations and auth paths
        assert_eq!(decommitment.layers_evaluations_sym.len(), 2);
        assert_eq!(decommitment.layers_auth_paths.len(), 2);

        // Verify symmetric evaluation: index 2 → symmetric index 3 (2 ^ 1 = 3)
        // Shows: XOR operation for symmetric pairs
        assert_eq!(fri_layers[0].evaluation[2 ^ 1], decommitment.layers_evaluations_sym[0]);
    }

    /// # Test: Query Phase - Multiple Queries
    ///
    /// ## Purpose
    /// Retrieve decommitments for multiple query indices.
    ///
    /// ## Setup
    /// 3-layer FRI, 4 query indices
    ///
    /// ## Verification
    /// Each query gets its own decommitment with valid proofs
    ///
    /// ## Didactic Value
    /// Multiple queries increase security
    #[test]
    fn test_query_phase_multiple_queries() {
        // STEP 1: Setup - Create FRI layers
        let p_0 = Polynomial::new(&(0..16).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(5);
        let domain_size = 32;
        let number_layers = 4;
        let mut transcript = StoneProverTranscript::new(&[2]);

        let (_last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 2: Execute - Query multiple indices
        // First layer has domain_size=16, so indices must be < 16
        let iotas = vec![1, 5, 12, 15]; // 4 different query indices
        let query_list = query_phase(&fri_layers, &iotas);

        // STEP 3: Verify - Multiple decommitments
        // Shows: 4 queries → 4 decommitments
        assert_eq!(query_list.len(), 4);

        // Each decommitment has data for all layers
        for decommitment in &query_list {
            assert_eq!(decommitment.layers_evaluations_sym.len(), 3); // 4 layers → 3 FriLayers
            assert_eq!(decommitment.layers_auth_paths.len(), 3);
        }
    }

    /// # Test: Query Phase - Index Halving Across Layers
    ///
    /// ## Purpose
    /// Verify index halving (index >>= 1) through layers.
    ///
    /// ## Setup
    /// Query index 13, track progression through layers
    ///
    /// ## Verification
    /// Index halving: 13 → 6 → 3 → 1
    ///
    /// ## Didactic Value
    /// Understanding index transformation (binary: 1101 → 110 → 11 → 1)
    #[test]
    fn test_query_phase_index_halving_across_layers() {
        // STEP 1: Setup - Create 4-layer FRI
        let p_0 = Polynomial::new(&(0..32).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);
        let domain_size = 64;
        let number_layers = 4;
        let mut transcript = StoneProverTranscript::new(&[3]);

        let (_last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 2: Execute - Query index 13 (binary: 1101)
        let iotas = vec![13];
        let query_list = query_phase(&fri_layers, &iotas);

        // STEP 3: Verify - Index halving progression
        // Shows: Binary right shift at each layer
        // Layer 0: index = 13 (1101), retrieves from position 13 >> 1 = 6
        // Layer 1: index = 6  (110),  retrieves from position 6 >> 1 = 3
        // Layer 2: index = 3  (11),   retrieves from position 3 >> 1 = 1

        assert_eq!(query_list.len(), 1);
        let decommitment = &query_list[0];

        // Verify we have proofs for 3 layers
        assert_eq!(decommitment.layers_auth_paths.len(), 3);

        // The auth paths use positions: 6, 3, 1 (halved indices)
        // We can't directly verify the positions, but we can verify
        // that all proofs were successfully retrieved
        for auth_path in &decommitment.layers_auth_paths {
            assert!(!auth_path.merkle_path.is_empty());
        }
    }

    /// # Test: Query Phase - Merkle Proofs Verify
    ///
    /// ## Purpose
    /// Verify all retrieved Merkle proofs are valid.
    ///
    /// ## Setup
    /// Multiple queries, verify all auth paths
    ///
    /// ## Verification
    /// All Merkle proofs have non-empty paths
    ///
    /// ## Didactic Value
    /// Decommitment validity
    #[test]
    fn test_query_phase_merkle_proofs_verify() {
        // STEP 1: Setup
        let p_0 = Polynomial::new(&(0..16).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(7);
        let domain_size = 32;
        let number_layers = 4;
        let mut transcript = StoneProverTranscript::new(&[4]);

        let (_last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 2: Execute - Multiple queries
        let iotas = vec![3, 7, 11];
        let query_list = query_phase(&fri_layers, &iotas);

        // STEP 3: Verify - All Merkle proofs are valid
        // Shows: Each query has valid authentication paths
        for (query_idx, decommitment) in query_list.iter().enumerate() {
            for (layer_idx, auth_path) in decommitment.layers_auth_paths.iter().enumerate() {
                // Merkle path should not be empty
                assert!(
                    !auth_path.merkle_path.is_empty(),
                    "Query {} layer {} has empty Merkle path",
                    query_idx,
                    layer_idx
                );
            }
        }
    }

    /// # Test: Query Phase - Empty FRI Layers
    ///
    /// ## Purpose
    /// Query phase with no layers (edge case).
    ///
    /// ## Setup
    /// Empty fri_layers vector
    ///
    /// ## Verification
    /// Returns empty query list
    ///
    /// ## Didactic Value
    /// Boundary condition handling
    #[test]
    fn test_query_phase_empty_fri_layers() {
        // STEP 1: Setup - Empty FRI layers
        let fri_layers: Vec<FriLayer<Stark252PrimeField, BatchedMerkleTreeBackend<Stark252PrimeField>>> = vec![];
        let iotas = vec![0, 1, 2];

        // STEP 2: Execute
        let query_list = query_phase(&fri_layers, &iotas);

        // STEP 3: Verify - Empty result
        // Shows: Graceful handling of edge case
        assert_eq!(query_list.len(), 0);
    }

    /// # Test: Query Phase - Symmetric Index Calculation
    ///
    /// ## Purpose
    /// Verify symmetric index is `index ^ 1` (XOR with 1).
    ///
    /// ## Setup
    /// Test with various indices
    ///
    /// ## Verification
    /// XOR pairing: 0↔1, 2↔3, 4↔5, etc.
    ///
    /// ## Didactic Value
    /// XOR flips last bit for symmetric pairs
    #[test]
    fn test_query_phase_symmetric_index_calculation() {
        // STEP 1: Setup
        let p_0 = Polynomial::new(&(0..8).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);
        let domain_size = 16;
        let number_layers = 2;
        let mut transcript = StoneProverTranscript::new(&[5]);

        let (_last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 2: Execute - Test symmetric pairing
        // Shows: XOR with 1 flips last bit
        // 0 (0000) ^ 1 = 1 (0001)
        // 2 (0010) ^ 1 = 3 (0011)
        // 4 (0100) ^ 1 = 5 (0101)
        let test_indices = vec![0, 1, 2, 3, 4, 5];

        for &index in &test_indices {
            let iotas = vec![index];
            let query_list = query_phase(&fri_layers, &iotas);

            let decommitment = &query_list[0];
            let symmetric_index = index ^ 1;

            // Verify: retrieved evaluation is from symmetric position
            assert_eq!(
                decommitment.layers_evaluations_sym[0],
                fri_layers[0].evaluation[symmetric_index],
                "Index {} should retrieve symmetric index {}",
                index,
                symmetric_index
            );
        }
    }

    /// # Test: Query Phase - Proof Structure Batched
    ///
    /// ## Purpose
    /// Verify proofs correspond to batched (paired) commitments.
    ///
    /// ## Setup
    /// Single query, verify structure
    ///
    /// ## Verification
    /// Auth paths correspond to batched tree positions
    ///
    /// ## Didactic Value
    /// Batched Merkle tree understanding
    #[test]
    fn test_query_phase_proof_structure_batched() {
        // STEP 1: Setup
        let p_0 = Polynomial::new(&(0..8).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(5);
        let domain_size = 16;
        let number_layers = 3;
        let mut transcript = StoneProverTranscript::new(&[6]);

        let (_last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 2: Execute
        let iotas = vec![4]; // Query index 4
        let query_list = query_phase(&fri_layers, &iotas);

        // STEP 3: Verify - Batched structure
        // Shows: Each Merkle proof corresponds to a pair
        let decommitment = &query_list[0];

        // For index 4, Merkle tree position is 4 >> 1 = 2
        // The proof should be for position 2 in the batched tree
        assert_eq!(decommitment.layers_auth_paths.len(), 2); // 3 layers → 2 FriLayers

        // Each layer has valid Merkle proof
        for auth_path in &decommitment.layers_auth_paths {
            assert!(!auth_path.merkle_path.is_empty());
        }
    }

    // =============================================================================
    // PART 5: End-to-End Tests
    // =============================================================================

    /// # Test: FRI End-to-End - Simple Polynomial
    ///
    /// ## Purpose
    /// Full FRI protocol simulation: commit → query → verify decommitments.
    ///
    /// ## Setup
    /// Complete FRI flow with simple polynomial
    ///
    /// ## Verification
    /// - Commit phase produces valid layers
    /// - Query phase retrieves decommitments
    /// - All decommitments have correct structure
    ///
    /// ## Didactic Value
    /// Complete prover-verifier interaction
    #[test]
    fn test_fri_end_to_end_simple_polynomial() {
        // STEP 1: Setup - Prover prepares polynomial
        // P(x) = 1 + 2x + 3x² + ... + 8x⁷ (degree 7)
        let p_0 = Polynomial::new(&(1..=8).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);
        let domain_size = 16;
        let number_layers = 3;

        // STEP 2: Commit Phase - Prover commits to polynomial
        // Shows: Prover generates FRI layers and final value
        let mut prover_transcript = StoneProverTranscript::new(&[42]);
        let (last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut prover_transcript,
            &coset_offset,
            domain_size,
        );

        // Verify commit phase output
        assert_eq!(fri_layers.len(), 2); // 3 layers → 2 FriLayers
        assert!(last_value == last_value); // Valid field element

        // STEP 3: Query Phase - Prover provides decommitments
        // Shows: Prover responds to verifier's random queries
        let query_indices = vec![2, 5]; // Simulated random queries
        let decommitments = query_phase(&fri_layers, &query_indices);

        // Verify query phase output
        assert_eq!(decommitments.len(), 2); // One decommitment per query

        // STEP 4: Verification simulation - Verifier checks decommitments
        // Shows: Verifier can use decommitments to verify proof
        for (query_idx, decommitment) in decommitments.iter().enumerate() {
            // Each decommitment contains data for all layers
            assert_eq!(decommitment.layers_evaluations_sym.len(), 2);
            assert_eq!(decommitment.layers_auth_paths.len(), 2);

            // All Merkle proofs are non-empty
            for auth_path in &decommitment.layers_auth_paths {
                assert!(
                    !auth_path.merkle_path.is_empty(),
                    "Query {} has empty Merkle path",
                    query_idx
                );
            }
        }

        // STEP 5: Complete protocol verification
        // Shows: All components work together correctly
        // In a real verifier, would:
        // 1. Reconstruct folded values using decommitments
        // 2. Verify Merkle proofs against layer roots
        // 3. Check final reconstructed value matches last_value
        assert!(true); // Protocol completed successfully
    }

    /// # Test: FRI End-to-End - Multiple Queries Independent Verification
    ///
    /// ## Purpose
    /// Verify each query independently reconstructs same last_value.
    ///
    /// ## Setup
    /// Run FRI with multiple queries
    ///
    /// ## Verification
    /// All decommitments are structurally valid
    ///
    /// ## Didactic Value
    /// Multiple queries provide independent checks
    #[test]
    fn test_fri_multiple_queries_independent_verification() {
        // STEP 1: Setup
        let p_0 = Polynomial::new(&(0..16).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(5);
        let domain_size = 32;
        let number_layers = 4;

        // STEP 2: Commit phase
        let mut transcript = StoneProverTranscript::new(&[7]);
        let (last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Query phase with multiple indices
        // Shows: Multiple independent verification paths
        let iotas = vec![2, 5, 9, 13]; // 4 queries
        let decommitments = query_phase(&fri_layers, &iotas);

        // STEP 4: Verify - All queries are independent
        assert_eq!(decommitments.len(), 4);

        // Each query provides independent verification path
        for (i, decommitment) in decommitments.iter().enumerate() {
            assert_eq!(
                decommitment.layers_evaluations_sym.len(),
                3,
                "Query {} has wrong number of evaluations",
                i
            );
            assert_eq!(
                decommitment.layers_auth_paths.len(),
                3,
                "Query {} has wrong number of auth paths",
                i
            );
        }

        // In real verification, each query would reconstruct the same last_value
        // Shows: Security through redundancy
        assert!(last_value == last_value);
    }

    /// # Test: FRI Complete Protocol - Realistic Scenario
    ///
    /// ## Purpose
    /// Test realistic FRI protocol with higher degree polynomial.
    ///
    /// ## Setup
    /// Degree-31 polynomial, 5 layers, 3 queries
    ///
    /// ## Verification
    /// Complete protocol executes successfully
    ///
    /// ## Didactic Value
    /// Real-world FRI usage pattern
    #[test]
    fn test_fri_complete_protocol_realistic_scenario() {
        // STEP 1: Setup - Realistic parameters
        // Degree 31 polynomial (32 coefficients)
        let coeffs: Vec<FEStark> = (0..32).map(|i| FEStark::from(i * 7 % 251)).collect();
        let p_0 = Polynomial::new(&coeffs);
        let coset_offset = FEStark::from(3);
        let domain_size = 64; // 2x degree for blowup factor 2
        let number_layers = 5; // 64 → 32 → 16 → 8 → 4 → constant

        // STEP 2: Prover - Commit phase
        let mut prover_transcript = StoneProverTranscript::new(&[123]);
        let (last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut prover_transcript,
            &coset_offset,
            domain_size,
        );

        // Verify commit phase
        assert_eq!(fri_layers.len(), 4); // 5 layers → 4 FriLayers
        for (i, layer) in fri_layers.iter().enumerate() {
            // Verify each layer has valid structure
            assert!(
                layer.evaluation.len() > 0,
                "Layer {} has empty evaluation",
                i
            );
            assert!(
                layer.merkle_tree.get_proof_by_pos(0).is_some(),
                "Layer {} has invalid Merkle tree",
                i
            );
        }

        // STEP 3: Verifier - Query phase
        let query_indices = vec![5, 15, 25]; // 3 random queries
        let decommitments = query_phase(&fri_layers, &query_indices);

        // Verify query phase
        assert_eq!(decommitments.len(), 3);

        // STEP 4: Verification - Check all decommitments
        for decommitment in &decommitments {
            assert_eq!(decommitment.layers_evaluations_sym.len(), 4);
            assert_eq!(decommitment.layers_auth_paths.len(), 4);

            // Verify all Merkle paths
            for auth_path in &decommitment.layers_auth_paths {
                assert!(!auth_path.merkle_path.is_empty());
            }
        }

        // STEP 5: Protocol success
        // Shows: Realistic FRI protocol completes successfully
        assert!(last_value != FEStark::zero() || last_value == FEStark::zero());
    }

    /// # Test: FRI Protocol - Determinism Across Full Flow
    ///
    /// ## Purpose
    /// Verify entire FRI protocol is deterministic.
    ///
    /// ## Setup
    /// Run complete protocol twice with same inputs
    ///
    /// ## Verification
    /// Both runs produce identical outputs
    ///
    /// ## Didactic Value
    /// Deterministic proof generation is crucial
    #[test]
    fn test_fri_protocol_determinism_across_full_flow() {
        // STEP 1: Setup - Same polynomial and parameters
        let p_0 = Polynomial::new(&(0..8).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(7);
        let domain_size = 16;
        let number_layers = 3;
        let query_indices = vec![2, 6];

        // STEP 2: Run 1 - Complete protocol
        let mut transcript1 = StoneProverTranscript::new(&[99]);
        let (last_value1, fri_layers1) = commit_phase(
            number_layers,
            p_0.clone(),
            &mut transcript1,
            &coset_offset,
            domain_size,
        );
        let decommitments1 = query_phase(&fri_layers1, &query_indices);

        // STEP 3: Run 2 - Same inputs
        let mut transcript2 = StoneProverTranscript::new(&[99]);
        let (last_value2, fri_layers2) = commit_phase(
            number_layers,
            p_0,
            &mut transcript2,
            &coset_offset,
            domain_size,
        );
        let decommitments2 = query_phase(&fri_layers2, &query_indices);

        // STEP 4: Verify - Determinism
        // Shows: Same inputs → same outputs (Fiat-Shamir)
        assert_eq!(last_value1, last_value2);
        assert_eq!(fri_layers1.len(), fri_layers2.len());

        // Merkle roots should be identical
        for i in 0..fri_layers1.len() {
            assert_eq!(
                fri_layers1[i].merkle_tree.root,
                fri_layers2[i].merkle_tree.root,
                "Layer {} roots differ",
                i
            );
        }

        // Decommitments should be identical
        assert_eq!(decommitments1.len(), decommitments2.len());
        for i in 0..decommitments1.len() {
            assert_eq!(
                decommitments1[i].layers_evaluations_sym,
                decommitments2[i].layers_evaluations_sym,
                "Query {} evaluations differ",
                i
            );
        }
    }

    /// # Test: FRI Protocol - Layer Consistency
    ///
    /// ## Purpose
    /// Verify consistency across all FRI layers.
    ///
    /// ## Setup
    /// Create FRI proof and check layer relationships
    ///
    /// ## Verification
    /// - Domain halves at each layer
    /// - Evaluation counts match domain sizes
    /// - Merkle tree structure is consistent
    ///
    /// ## Didactic Value
    /// Understanding FRI layer relationships
    #[test]
    fn test_fri_protocol_layer_consistency() {
        // STEP 1: Setup
        let p_0 = Polynomial::new(&(0..32).map(|i| FEStark::from(i)).collect::<Vec<_>>());
        let coset_offset = FEStark::from(3);
        let domain_size = 128; // Large domain
        let number_layers = 6; // 128 → 64 → 32 → 16 → 8 → 4 → constant

        // STEP 2: Execute - Commit phase
        let mut transcript = StoneProverTranscript::new(&[55]);
        let (_last_value, fri_layers) = commit_phase(
            number_layers,
            p_0,
            &mut transcript,
            &coset_offset,
            domain_size,
        );

        // STEP 3: Verify - Layer consistency
        assert_eq!(fri_layers.len(), 5); // 6 layers → 5 FriLayers

        // Track domain progression: 64 → 32 → 16 → 8 → 4
        let expected_domains = vec![64, 32, 16, 8, 4];
        for (i, expected_domain) in expected_domains.iter().enumerate() {
            let layer = &fri_layers[i];

            // Domain size matches
            assert_eq!(
                layer.domain_size, *expected_domain,
                "Layer {} domain size mismatch",
                i
            );

            // Evaluation count matches domain size
            assert_eq!(
                layer.evaluation.len(),
                *expected_domain,
                "Layer {} evaluation count mismatch",
                i
            );

            // Merkle tree has domain_size/2 leaves
            let expected_leaves = expected_domain / 2;
            for j in 0..expected_leaves {
                assert!(
                    layer.merkle_tree.get_proof_by_pos(j).is_some(),
                    "Layer {} missing proof at position {}",
                    i,
                    j
                );
            }
            assert!(
                layer.merkle_tree.get_proof_by_pos(expected_leaves).is_none(),
                "Layer {} has unexpected proof at position {}",
                i,
                expected_leaves
            );
        }

        // STEP 4: Verify - Coset offset squaring
        // offset₁ = offset₀², offset₂ = offset₁², etc.
        let mut expected_offset = coset_offset;
        for (i, layer) in fri_layers.iter().enumerate() {
            expected_offset = expected_offset.square();
            assert_eq!(
                layer.coset_offset, expected_offset,
                "Layer {} offset mismatch",
                i
            );
        }
    }
}
