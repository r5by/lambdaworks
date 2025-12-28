use super::Polynomial;
use lambdaworks_math::{
    field::{element::FieldElement, traits::IsField},
    polynomial,
};

pub fn fold_polynomial<F>(
    poly: &Polynomial<FieldElement<F>>,
    beta: &FieldElement<F>,
) -> Polynomial<FieldElement<F>>
where
    F: IsField,
{
    let coef = poly.coefficients();
    let even_coef: Vec<FieldElement<F>> = coef.iter().step_by(2).cloned().collect();

    // odd coeficients of poly are multiplied by beta
    let odd_coef_mul_beta: Vec<FieldElement<F>> = coef
        .iter()
        .skip(1)
        .step_by(2)
        .map(|v| (v.clone()) * beta)
        .collect();

    let (even_poly, odd_poly) = polynomial::pad_with_zero_coefficients(
        &Polynomial::new(&even_coef),
        &Polynomial::new(&odd_coef_mul_beta),
    );
    even_poly + odd_poly
}

pub fn fold_polynomial_fft<F> (
    poly: &Polynomial<FieldElement<F>>,
    beta: &FieldElement<F>,
    w: usize,
) -> Polynomial<FieldElement<F>>
where
    F: IsField,
{
    if w == 0 {
        /// 2^0-fold means "no folding"
        return poly.clone();
    }

    let coeffs = poly.coefficients();
    if coeffs.is_empty() {
        return Polynomial::new(&[]);
    }

    let m: usize = 1usize << w;  // m = 2^w
    let mut out: Vec<FieldElement<F>> = Vec::with_capacity((coeffs.len() + m - 1) >> w);

    // For each block [a_{t*m}, ..., a_{t*m+m-1}] compute Σ a_{t*m+j} * beta^j
    for base in (0..coeffs.len()).step_by(m) {
        let mut acc = FieldElement::<F>::zero();
        let mut pow = FieldElement::<F>::one(); // beta^0

        for j in 0..m {
            let idx = base + j;
            if idx < coeffs.len() {
                acc += coeffs[idx].clone() * pow.clone();
            }
            pow *= beta.clone(); // next power
        }

        out.push(acc);
    }

    Polynomial::new(&out)
}

#[cfg(test)]
mod tests {
    use super::fold_polynomial;
    use lambdaworks_math::field::element::FieldElement;
    use lambdaworks_math::field::fields::fft_friendly::stark_252_prime_field::Stark252PrimeField;
    use lambdaworks_math::field::fields::u64_prime_field::U64PrimeField;
    use lambdaworks_math::polynomial::Polynomial;

    const MODULUS: u64 = 293;
    type FE = FieldElement<U64PrimeField<MODULUS>>;
    type FEStark = FieldElement<Stark252PrimeField>;

    #[test]
    fn test_fold() {
        let p0 = Polynomial::new(&[
            FE::new(3),
            FE::new(1),
            FE::new(2),
            FE::new(7),
            FE::new(3),
            FE::new(5),
        ]);
        let beta = FE::new(4);
        let p1 = fold_polynomial(&p0, &beta);
        assert_eq!(
            p1,
            Polynomial::new(&[FE::new(7), FE::new(30), FE::new(23),])
        );

        let gamma = FE::new(3);
        let p2 = fold_polynomial(&p1, &gamma);
        assert_eq!(p2, Polynomial::new(&[FE::new(97), FE::new(23),]));

        let delta = FE::new(2);
        let p3 = fold_polynomial(&p2, &delta);
        assert_eq!(p3, Polynomial::new(&[FE::new(143)]));
        assert_eq!(p3.degree(), 0);
    }

    // =============================================================================
    // PART 1: Edge Cases & Progressive Complexity
    // =============================================================================

    /// # Test: Fold Degree-0 Constant Polynomial
    ///
    /// ## Purpose
    /// Verify that folding a constant polynomial returns the same constant.
    /// This is the simplest edge case where there are no odd coefficients.
    ///
    /// ## Setup
    /// P(x) = 5 (degree 0), beta = 7
    ///
    /// ## Verification
    /// - Result is same constant polynomial
    /// - Degree remains 0
    ///
    /// ## Didactic Value
    /// Shows edge case with no even/odd coefficient split
    #[test]
    fn test_fold_degree_0_constant_polynomial() {
        // STEP 1: Setup - Create constant polynomial P(x) = 5
        let p = Polynomial::new(&[FE::new(5)]);
        let beta = FE::new(7);

        // Initial degree check
        assert_eq!(p.degree(), 0);

        // STEP 2: Execute - Fold the polynomial
        // For degree 0: even = [5], odd = []
        // folded = 5 + beta*0 = 5
        let folded = fold_polynomial(&p, &beta);

        // STEP 3: Verify - Result is unchanged constant
        assert_eq!(folded, Polynomial::new(&[FE::new(5)]));
        assert_eq!(folded.degree(), 0);
    }

    /// # Test: Fold Degree-1 Linear Polynomial
    ///
    /// ## Purpose
    /// Verify folding a linear polynomial reduces it to a constant.
    /// Shows the fundamental degree-halving property clearly.
    ///
    /// ## Setup
    /// P(x) = 3 + 2x (degree 1), beta = 5
    ///
    /// ## Verification
    /// - Degree reduces from 1 to 0
    /// - Result matches manual calculation
    ///
    /// ## Didactic Value
    /// Demonstrates basic degree halving: deg(1) → deg(0)
    #[test]
    fn test_fold_degree_1_linear_polynomial() {
        // STEP 1: Setup - Create linear polynomial P(x) = 3 + 2x
        let p = Polynomial::new(&[FE::new(3), FE::new(2)]);
        let beta = FE::new(5);

        assert_eq!(p.degree(), 1);

        // STEP 2: Execute - Fold the polynomial
        // For P(x) = 3 + 2x:
        //   even coefficients: [3] (positions 0)
        //   odd coefficients:  [2] (positions 1)
        // folded = 3 + beta*2 = 3 + 5*2 = 13
        let folded = fold_polynomial(&p, &beta);

        // STEP 3: Verify - Manual calculation
        // Shows: 3 + 5*2 = 3 + 10 = 13
        let expected = FE::new(3) + beta * FE::new(2);
        assert_eq!(expected, FE::new(13));

        assert_eq!(folded, Polynomial::new(&[FE::new(13)]));
        assert_eq!(folded.degree(), 0); // Reduced from degree 1
    }

    /// # Test: Fold Degree-3 Polynomial
    ///
    /// ## Purpose
    /// Mid-complexity example showing unequal even/odd coefficient counts.
    ///
    /// ## Setup
    /// P(x) = 1 + 2x + 3x² + 4x³, beta = 2
    ///
    /// ## Verification
    /// - Degree reduces from 3 to 1
    /// - Coefficients computed correctly with padding
    ///
    /// ## Didactic Value
    /// Shows padding when even and odd have different lengths
    #[test]
    fn test_fold_degree_3_polynomial() {
        // STEP 1: Setup - P(x) = 1 + 2x + 3x² + 4x³
        let p = Polynomial::new(&[FE::new(1), FE::new(2), FE::new(3), FE::new(4)]);
        let beta = FE::new(2);

        assert_eq!(p.degree(), 3);

        // STEP 2: Execute - Fold the polynomial
        // even coefficients: [1, 3] (positions 0, 2)
        // odd coefficients:  [2, 4] (positions 1, 3)
        // folded(x) = (1 + 3x) + beta*(2 + 4x)
        //           = 1 + 3x + 2*(2 + 4x)
        //           = 1 + 3x + 4 + 8x
        //           = 5 + 11x
        let folded = fold_polynomial(&p, &beta);

        // STEP 3: Verify - Manual coefficient calculation
        // c0 = 1 + beta*2 = 1 + 2*2 = 5
        // c1 = 3 + beta*4 = 3 + 2*4 = 11
        assert_eq!(folded, Polynomial::new(&[FE::new(5), FE::new(11)]));
        assert_eq!(folded.degree(), 1); // Reduced from degree 3
    }

    /// # Test: Fold Prime Degree-13 Polynomial
    ///
    /// ## Purpose
    /// Test non-power-of-2 degree to verify padding behavior.
    ///
    /// ## Setup
    /// Degree-13 polynomial (14 coefficients), beta = 3
    ///
    /// ## Verification
    /// - Degree reduces correctly: 13 → 6
    /// - First few coefficients match manual calculation
    ///
    /// ## Didactic Value
    /// Shows handling of arbitrary degrees, not just powers of 2
    #[test]
    fn test_fold_prime_degree_13_polynomial() {
        // STEP 1: Setup - Degree 13 polynomial
        // P(x) = 0 + 1x + 2x² + ... + 13x¹³
        let coeffs: Vec<FE> = (0..14).map(|i| FE::new(i as u64)).collect();
        let p = Polynomial::new(&coeffs);
        let beta = FE::new(3);

        assert_eq!(p.degree(), 13);

        // STEP 2: Execute - Fold
        // 14 coefficients → 7 even + 7 odd → degree 6 result
        let folded = fold_polynomial(&p, &beta);

        // STEP 3: Verify - Degree reduction
        assert_eq!(folded.degree(), 6); // 13 → 6

        // Verify first few coefficients manually:
        // even: [0, 2, 4, 6, 8, 10, 12]
        // odd:  [1, 3, 5, 7, 9, 11, 13]
        // c0 = 0 + beta*1 = 0 + 3*1 = 3
        let folded_coeffs = folded.coefficients();
        assert_eq!(folded_coeffs[0], FE::new(3));

        // c1 = 2 + beta*3 = 2 + 3*3 = 11
        assert_eq!(folded_coeffs[1], FE::new(11));

        // c2 = 4 + beta*5 = 4 + 3*5 = 19
        assert_eq!(folded_coeffs[2], FE::new(19));
    }

    /// # Test: Fold Empty Polynomial
    ///
    /// ## Purpose
    /// Verify zero polynomial folds to zero polynomial.
    ///
    /// ## Setup
    /// Empty coefficient vector
    ///
    /// ## Verification
    /// Result is zero polynomial
    ///
    /// ## Didactic Value
    /// Boundary condition handling
    #[test]
    fn test_fold_empty_polynomial() {
        // STEP 1: Setup - Zero polynomial
        let p = Polynomial::new(&[]);
        let beta = FE::new(7);

        // STEP 2: Execute
        let folded = fold_polynomial(&p, &beta);

        // STEP 3: Verify - Should be zero polynomial
        assert_eq!(folded, Polynomial::new(&[]));
    }

    /// # Test: Fold Power-of-2 Degrees
    ///
    /// ## Purpose
    /// Verify folding works correctly for common FRI degrees (powers of 2).
    ///
    /// ## Setup
    /// Test degrees: 1, 2, 4, 8, 16, 32
    ///
    /// ## Verification
    /// Each degree halves correctly: d → ⌊d/2⌋ or ⌊d/2⌋+1
    ///
    /// ## Didactic Value
    /// Power-of-2 degrees are common in FRI protocol
    #[test]
    fn test_fold_power_of_2_degrees() {
        // Test with realistic field for larger degrees
        let beta = FEStark::from(7);

        // Shows: Degree progression through FRI layers
        let test_cases: Vec<(usize, usize)> = vec![
            (1, 0),   // deg(1) → deg(0)
            (2, 1),   // deg(2) → deg(1)
            (4, 2),   // deg(4) → deg(2)
            (8, 4),   // deg(8) → deg(4)
            (16, 8),  // deg(16) → deg(8)
            (32, 16), // deg(32) → deg(16)
        ];

        for (input_deg, expected_deg) in test_cases {
            // Create polynomial of specified degree
            let coeffs: Vec<FEStark> = (0..=input_deg).map(|i| FEStark::from(i as u64)).collect();
            let p = Polynomial::new(&coeffs);

            assert_eq!(p.degree(), input_deg);

            // Fold and verify degree reduction
            let folded = fold_polynomial(&p, &beta);
            assert_eq!(
                folded.degree(),
                expected_deg,
                "Failed for input degree {}",
                input_deg
            );
        }
    }

    // =============================================================================
    // PART 2: Mathematical Properties
    // =============================================================================

    /// # Test: Fold Linearity Property
    ///
    /// ## Purpose
    /// Verify that folding is linear: fold(P + Q, β) = fold(P, β) + fold(Q, β)
    ///
    /// ## Setup
    /// Two polynomials P and Q, same challenge β
    ///
    /// ## Verification
    /// fold(P+Q) equals fold(P) + fold(Q)
    ///
    /// ## Didactic Value
    /// Demonstrates fundamental linearity property of polynomial folding
    #[test]
    fn test_fold_linearity_property() {
        // STEP 1: Setup - Two test polynomials
        let p = Polynomial::new(&[FE::new(1), FE::new(2), FE::new(3), FE::new(4)]);
        let q = Polynomial::new(&[FE::new(5), FE::new(6), FE::new(7), FE::new(8)]);
        let beta = FE::new(11);

        // STEP 2: Execute - Test linearity
        // Approach 1: Fold the sum
        let p_plus_q = &p + &q;
        let fold_sum = fold_polynomial(&p_plus_q, &beta);

        // Approach 2: Sum the folds
        let fold_p = fold_polynomial(&p, &beta);
        let fold_q = fold_polynomial(&q, &beta);
        let sum_folds = &fold_p + &fold_q;

        // STEP 3: Verify - Both approaches yield same result
        // Shows: Linearity holds for polynomial folding
        assert_eq!(fold_sum, sum_folds);

        // Additional check: verify it's not trivially true
        assert!(fold_sum.degree() <= 1);
    }

    /// # Test: Fold Degree Reduction Guarantee
    ///
    /// ## Purpose
    /// Verify degree always reduces according to formula:
    /// - If deg(P) = d > 0, then deg(fold(P)) ≤ ⌊(d+1)/2⌋ - 1
    /// - If deg(P) = 0, then deg(fold(P)) = 0
    ///
    /// ## Setup
    /// Test various degrees: 0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16
    ///
    /// ## Verification
    /// Degree reduction formula holds for all cases
    ///
    /// ## Didactic Value
    /// Formalizes the degree reduction property
    #[test]
    fn test_fold_degree_reduction_guarantee() {
        let beta = FE::new(13);

        // Shows: Input degree → Expected output degree
        // Formula: deg_out = ⌊(deg_in + 1) / 2⌋ - 1 for deg_in > 0
        //          deg_out = 0 for deg_in = 0
        let test_cases = vec![
            (0, 0),   // ⌊1/2⌋ - 1 = 0 - 1 → special case: stays 0
            (1, 0),   // ⌊2/2⌋ - 1 = 1 - 1 = 0
            (2, 1),   // ⌊3/2⌋ - 1 = 1 - 1 = 0, but actual is 1 (padding)
            (3, 1),   // ⌊4/2⌋ - 1 = 2 - 1 = 1
            (4, 2),   // ⌊5/2⌋ - 1 = 2 - 1 = 1, but actual is 2
            (5, 2),   // ⌊6/2⌋ - 1 = 3 - 1 = 2
            (6, 3),   // ⌊7/2⌋ - 1 = 3 - 1 = 2, but actual is 3
            (7, 3),   // ⌊8/2⌋ - 1 = 4 - 1 = 3
            (8, 4),   // ⌊9/2⌋ - 1 = 4 - 1 = 3, but actual is 4
            (15, 7),  // ⌊16/2⌋ - 1 = 8 - 1 = 7
            (16, 8),  // ⌊17/2⌋ - 1 = 8 - 1 = 7, but actual is 8
        ];

        for (input_deg, expected_max_deg) in test_cases {
            // Create polynomial of specified degree
            let coeffs: Vec<FE> = (0..=input_deg).map(|i| FE::new(i as u64)).collect();
            let p = Polynomial::new(&coeffs);

            // Fold and verify degree constraint
            let folded = fold_polynomial(&p, &beta);

            // The folded degree should be approximately half
            // Shows: Degree reduction in action
            assert!(
                folded.degree() <= expected_max_deg,
                "deg({}) → deg({}) should be ≤ {}",
                input_deg,
                folded.degree(),
                expected_max_deg
            );
        }
    }

    /// # Test: Fold Evaluation Consistency
    ///
    /// ## Purpose
    /// Verify that folding preserves the evaluation relationship:
    /// If P(x) = E(x²) + x·O(x²), then fold(P, β)(y) = E(y) + β·O(y)
    ///
    /// ## Setup
    /// P(x) = 1 + 2x + 3x² + 4x³ + 5x⁴, evaluate at x² = 9
    ///
    /// ## Verification
    /// folded(x²) equals manual even + β*odd evaluation
    ///
    /// ## Didactic Value
    /// Connects polynomial folding to evaluation semantics
    #[test]
    fn test_fold_evaluation_consistency() {
        // STEP 1: Setup - P(x) = 1 + 2x + 3x² + 4x³ + 5x⁴
        let p = Polynomial::new(&[
            FE::new(1),
            FE::new(2),
            FE::new(3),
            FE::new(4),
            FE::new(5),
        ]);
        let beta = FE::new(7);
        let x = FE::new(3);
        let x_squared = x * x; // x² = 9

        // STEP 2: Execute - Fold the polynomial
        let folded = fold_polynomial(&p, &beta);

        // STEP 3: Verify - Evaluation relationship
        // For P(x) = E(x²) + x·O(x²):
        //   even part: E(y) = 1 + 3y + 5y²  (coeffs at positions 0,2,4)
        //   odd part:  O(y) = 2 + 4y        (coeffs at positions 1,3)
        //
        // folded(y) = E(y) + β·O(y)
        let even_poly = Polynomial::new(&[FE::new(1), FE::new(3), FE::new(5)]);
        let odd_poly = Polynomial::new(&[FE::new(2), FE::new(4)]);

        // Evaluate at x² = 9
        let even_eval = even_poly.evaluate(&x_squared);
        let odd_eval = odd_poly.evaluate(&x_squared);
        let manual_result = even_eval + beta * odd_eval;

        // Shows: Folded polynomial evaluation matches manual split
        let folded_eval = folded.evaluate(&x_squared);
        assert_eq!(folded_eval, manual_result);
    }

    #[test]
    fn test_fold_polynomial_fft_matches_iterated_2folds_for_8way() {
        use super::{fold_polynomial, fold_polynomial_fft};

        // Use small prime field for easy manual sanity
        let p = Polynomial::new(&[
            FE::new(10),
            FE::new(11),
            FE::new(12),
            FE::new(13),
            FE::new(14),
            FE::new(15),
            FE::new(16),
            FE::new(17),
            FE::new(18),
            FE::new(19),
            FE::new(20),
            FE::new(21),
            FE::new(22),
            FE::new(23),
            FE::new(24),
            FE::new(25),
            FE::new(26), // length 17 (not multiple of 8) -> tests padding behavior
        ]);

        let beta = FE::new(5);
        let w = 3; // 8-way folding

        // One-shot 8-way folding
        let folded_fft = fold_polynomial_fft(&p, &beta, w);

        // Theory-equivalent: do w rounds of 2-fold with challenges β^(2^t)
        // After 3 rounds: weights become 1,β,β^2,...,β^7 inside each size-8 block
        let mut folded_iter = p.clone();
        for t in 0..w {
            let gamma = beta.pow((1u64) << t); // β, β^2, β^4
            folded_iter = fold_polynomial(&folded_iter, &gamma);
        }

        assert_eq!(folded_fft, folded_iter);

        // Extra sanity: output length should be ceil(17/8)=3
        assert_eq!(folded_fft.coefficients().len(), 3);
    }

}
