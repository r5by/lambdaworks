use crate::{
    errors::CreationError,
    field::errors::FieldError,
    field::traits::{IsFFTField, IsField, IsPrimeField},
};

use crate::traits::ByteConversion;

#[derive(Debug, Clone, PartialEq, Eq)]

pub struct U32Field<const MODULUS: u32>;

impl ByteConversion for u32 {
    #[cfg(feature = "alloc")]
    fn to_bytes_be(&self) -> alloc::vec::Vec<u8> {
        unimplemented!()
    }

    #[cfg(feature = "alloc")]
    fn to_bytes_le(&self) -> alloc::vec::Vec<u8> {
        unimplemented!()
    }

    fn from_bytes_be(_bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        unimplemented!()
    }

    fn from_bytes_le(_bytes: &[u8]) -> Result<Self, crate::errors::ByteConversionError>
    where
        Self: Sized,
    {
        unimplemented!()
    }
}

impl<const MODULUS: u32> IsField for U32Field<MODULUS> {
    type BaseType = u32;

    fn add(a: &u32, b: &u32) -> u32 {
        ((*a as u128 + *b as u128) % MODULUS as u128) as u32
    }

    fn sub(a: &u32, b: &u32) -> u32 {
        (((*a as u128 + MODULUS as u128) - *b as u128) % MODULUS as u128) as u32
    }

    fn neg(a: &u32) -> u32 {
        MODULUS - a
    }

    fn mul(a: &u32, b: &u32) -> u32 {
        ((*a as u128 * *b as u128) % MODULUS as u128) as u32
    }

    fn div(a: &u32, b: &u32) -> Result<u32, FieldError> {
        let b_inv = &Self::inv(b)?;
        Ok(Self::mul(a, b_inv))
    }

    fn inv(a: &u32) -> Result<u32, FieldError> {
        if *a == 0 {
            return Err(FieldError::InvZeroError);
        }
        Ok(Self::pow(a, MODULUS - 2))
    }

    fn eq(a: &u32, b: &u32) -> bool {
        Self::from_base_type(*a) == Self::from_base_type(*b)
    }

    fn zero() -> u32 {
        0
    }

    fn one() -> u32 {
        1
    }

    fn from_u64(x: u64) -> u32 {
        (x % MODULUS as u64) as u32
    }

    fn from_base_type(x: u32) -> u32 {
        x % MODULUS
    }
}

impl<const MODULUS: u32> IsPrimeField for U32Field<MODULUS> {
    type RepresentativeType = u32;

    fn representative(a: &Self::BaseType) -> u32 {
        *a
    }

    /// Returns how many bits do you need to represent the biggest field element
    /// It expects the MODULUS to be a Prime
    fn field_bit_size() -> usize {
        ((MODULUS - 1).ilog2() + 1) as usize
    }

    /// Unimplemented for test fields
    fn from_hex(hex_string: &str) -> Result<Self::BaseType, crate::errors::CreationError> {
        let mut hex_string = hex_string;
        // Remove 0x if it's on the string
        let mut char_iterator = hex_string.chars();
        if hex_string.len() > 2
            && char_iterator.next().unwrap() == '0'
            && char_iterator.next().unwrap() == 'x'
        {
            hex_string = &hex_string[2..];
        }

        u32::from_str_radix(hex_string, 16).map_err(|_| CreationError::InvalidHexString)
    }

    #[cfg(feature = "std")]
    fn to_hex(x: &u32) -> String {
        format!("{x:X}")
    }
}

// 15 * 2^27 + 1;
pub type U32TestField = U32Field<2013265921>;
pub type U32TestFieldElement = crate::field::element::FieldElement<U32TestField>;

// These params correspond to the 2013265921 modulus.
impl IsFFTField for U32TestField {
    const TWO_ADICITY: u64 = 27;
    const TWO_ADIC_PRIMITVE_ROOT_OF_UNITY: u32 = 440532289;
}

#[cfg(test)]
mod tests_u32_test_field {
    use crate::field::{test_fields::u32_test_field::{U32TestField, U32TestFieldElement},
                       traits::IsPrimeField};

    // Basic usage demonstration
    #[test]
    fn usage_demo() {
        let five = U32TestFieldElement::from(5u64);
        let result = five * U32TestFieldElement::from(7u64);   // 5 * 7 in that field
        assert_eq!(result.representative(), 35)
    }

    #[test]
    fn is_zero_test() {

    }

    #[test]
    fn from_hex_for_b_is_11() {
        assert_eq!(U32TestField::from_hex("B").unwrap(), 11);
    }

    #[cfg(feature = "std")]
    #[test]
    fn to_hex_test() {
        let num = U32TestField::from_hex("B").unwrap();
        assert_eq!(U32TestField::to_hex(&num), "B");
    }

    #[test]
    fn bit_size_of_test_field_is_31() {
        assert_eq!(
            <U32TestField as crate::field::traits::IsPrimeField>::field_bit_size(),
            31
        );
    }

    // ============================================================
    // Additional illustrative examples demonstrating IsField and FieldElement usage
    // ============================================================

    #[test]
    fn field_addition_example() {
        // Demonstrate basic addition
        let a = U32TestFieldElement::from(123u64);
        let b = U32TestFieldElement::from(456u64);
        let result = a + b;
        assert_eq!(result.representative(), 579);
    }

    #[test]
    fn field_addition_with_modular_reduction() {
        // Show how addition wraps around the modulus
        // Using values close to modulus (2013265921)
        let a = U32TestFieldElement::from(2013265920u64);
        let b = U32TestFieldElement::from(5u64);
        let result = a + b;
        // (2013265920 + 5) mod 2013265921 = 2013265925 mod 2013265921 = 4
        assert_eq!(result.representative(), 4);
    }

    #[test]
    fn field_subtraction_example() {
        // Demonstrate basic subtraction
        let a = U32TestFieldElement::from(500u64);
        let b = U32TestFieldElement::from(300u64);
        let result = a - b;
        assert_eq!(result.representative(), 200);
    }

    #[test]
    fn field_subtraction_with_wraparound() {
        // Show how subtraction wraps around when result would be negative
        let a = U32TestFieldElement::from(10u64);
        let b = U32TestFieldElement::from(20u64);
        let result = a - b;
        // (10 - 20) mod 2013265921 = -10 mod 2013265921 = 2013265911
        assert_eq!(result.representative(), 2013265911);
    }

    #[test]
    fn field_multiplication_example() {
        // Demonstrate multiplication
        let a = U32TestFieldElement::from(123u64);
        let b = U32TestFieldElement::from(456u64);
        let result = a * b;
        assert_eq!(result.representative(), 56088);
    }

    #[test]
    fn field_multiplication_with_large_values() {
        // Show modular reduction in multiplication
        let a = U32TestFieldElement::from(1000000u64);
        let b = U32TestFieldElement::from(3000u64);
        let result = a * b;
        // 1000000 * 3000 = 3000000000, which exceeds modulus
        // 3000000000 mod 2013265921 = 986734079
        assert_eq!(result.representative(), 986734079);
    }

    #[test]
    fn field_division_example() {
        // Demonstrate division (multiplication by modular inverse)
        let a = U32TestFieldElement::from(100u64);
        let b = U32TestFieldElement::from(5u64);
        let result = (&a / &b).unwrap();
        // let result = (a / b).unwrap();
        assert_eq!(result.representative(), 20);
    }

    #[test]
    fn field_division_non_trivial() {
        // Division in finite fields is modular inverse multiplication
        let a = U32TestFieldElement::from(7u64);
        let b = U32TestFieldElement::from(3u64);
        let result = (&a / &b).unwrap();
        // Verify by multiplying back: (a/b) * b should equal a
        let verification = &result * &b;
        assert_eq!(verification.representative(), 7);
    }

    #[test]
    fn field_division_by_zero_returns_error() {
        // Division by zero returns an error (not a panic)
        let a = U32TestFieldElement::from(100u64);
        let b = U32TestFieldElement::zero();
        let result = &a / &b;
        assert!(result.is_err());
    }

    #[test]
    fn field_negation_example() {
        // Demonstrate additive inverse (negation)
        let a = U32TestFieldElement::from(42u64);
        let neg_a = -a.clone();
        // a + (-a) should equal zero
        let sum = a + neg_a;
        assert_eq!(sum, U32TestFieldElement::zero());
    }

    #[test]
    fn field_negation_explicit_value() {
        // Show the actual value of negation
        let a = U32TestFieldElement::from(100u64);
        let neg_a = -a;
        // -100 mod 2013265921 = 2013265821
        assert_eq!(neg_a.representative(), 2013265821);
    }

    #[test]
    fn field_multiplicative_inverse_example() {
        // Demonstrate multiplicative inverse
        let a = U32TestFieldElement::from(7u64);
        let a_inv = a.inv().unwrap();
        // a * a^(-1) should equal one
        let product = a * a_inv;
        assert_eq!(product, U32TestFieldElement::one());
    }

    #[test]
    fn field_inverse_of_small_value() {
        // Show explicit inverse value
        let two = U32TestFieldElement::from(2u64);
        let two_inv = two.inv().unwrap();
        // 2 * two_inv should equal 1
        let result = &two * &two_inv;
        assert_eq!(result, U32TestFieldElement::one());
        // The actual inverse of 2 in this field
        assert_eq!(two_inv.representative(), 1006632961);
    }

    #[test]
    fn field_inverse_of_zero_returns_error() {
        // Zero has no multiplicative inverse
        let zero = U32TestFieldElement::zero();
        let result = zero.inv();
        assert!(result.is_err());
    }

    #[test]
    fn field_identity_elements() {
        // Demonstrate additive and multiplicative identities
        let x = U32TestFieldElement::from(123u64);

        // Additive identity: x + 0 = x
        let with_zero = x.clone() + U32TestFieldElement::zero();
        assert_eq!(with_zero, x);

        // Multiplicative identity: x * 1 = x
        let with_one = x.clone() * U32TestFieldElement::one();
        assert_eq!(with_one, x);
    }

    #[test]
    fn field_exponentiation_example() {
        // Demonstrate repeated multiplication (power)
        let base = U32TestFieldElement::from(3u64);
        let result = base.pow(4u64); // 3^4 = 81
        assert_eq!(result.representative(), 81);
    }

    #[test]
    fn field_exponentiation_large_exponent() {
        // Show exponentiation with larger exponent
        let base = U32TestFieldElement::from(2u64);
        let result = base.pow(20u64); // 2^20 = 1048576
        assert_eq!(result.representative(), 1048576);
    }

    #[test]
    fn field_equality_and_comparison() {
        // Demonstrate equality checking
        let a = U32TestFieldElement::from(42u64);
        let b = U32TestFieldElement::from(42u64);
        let c = U32TestFieldElement::from(43u64);

        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn field_arithmetic_is_commutative() {
        // Demonstrate commutativity of addition and multiplication
        let a = U32TestFieldElement::from(17u64);
        let b = U32TestFieldElement::from(23u64);

        // Addition is commutative: a + b = b + a
        assert_eq!(a.clone() + b.clone(), b.clone() + a.clone());

        // Multiplication is commutative: a * b = b * a
        assert_eq!(a.clone() * b.clone(), b.clone() * a.clone());
    }

    #[test]
    fn field_arithmetic_is_associative() {
        // Demonstrate associativity
        let a = U32TestFieldElement::from(5u64);
        let b = U32TestFieldElement::from(7u64);
        let c = U32TestFieldElement::from(11u64);

        // Addition is associative: (a + b) + c = a + (b + c)
        let left_add = (a.clone() + b.clone()) + c.clone();
        let right_add = a.clone() + (b.clone() + c.clone());
        assert_eq!(left_add, right_add);

        // Multiplication is associative: (a * b) * c = a * (b * c)
        let left_mul = (a.clone() * b.clone()) * c.clone();
        let right_mul = a.clone() * (b.clone() * c.clone());
        assert_eq!(left_mul, right_mul);
    }

    #[test]
    fn field_distributive_property() {
        // Demonstrate distributivity: a * (b + c) = a * b + a * c
        let a = U32TestFieldElement::from(3u64);
        let b = U32TestFieldElement::from(5u64);
        let c = U32TestFieldElement::from(7u64);

        let left = a.clone() * (b.clone() + c.clone());
        let right = a.clone() * b + a.clone() * c;
        assert_eq!(left, right);
    }

    #[test]
    fn field_complex_expression() {
        // Demonstrate a more complex field arithmetic expression
        // Compute: (a + b) * (c - d) / e
        let a = U32TestFieldElement::from(10u64);
        let b = U32TestFieldElement::from(20u64);
        let c = U32TestFieldElement::from(50u64);
        let d = U32TestFieldElement::from(15u64);
        let e = U32TestFieldElement::from(7u64);

        let result = (&(&(a + b) * &(c - d)) / &e).unwrap();

        // Verify: should be (30 * 35) / 7 = 1050 / 7 = 150
        assert_eq!(result.representative(), 150);
    }

    #[test]
    fn field_from_u64() {
        // Show creation from u64
        let element = U32TestFieldElement::from(100u64);
        assert_eq!(element.representative(), 100);

        // Can also use From trait explicitly
        let element2: U32TestFieldElement = 100u64.into();
        assert_eq!(element, element2);
    }

    #[test]
    fn field_square_operation() {
        // Demonstrate squaring
        let a = U32TestFieldElement::from(123u64);
        let a_squared = a.square();
        let a_times_a = a.clone() * a.clone();

        assert_eq!(a_squared, a_times_a);
        assert_eq!(a_squared.representative(), 15129); // 123^2 = 15129
    }

    #[test]
    fn field_double_operation() {
        // Demonstrate doubling (adding to itself)
        let a = U32TestFieldElement::from(789u64);
        let doubled = a.double();
        let added = a.clone() + a.clone();

        assert_eq!(doubled, added);
        assert_eq!(doubled.representative(), 1578);
    }

    #[test]
    fn fermat_little_theorem_demonstration() {
        // Fermat's Little Theorem: a^(p-1) ≡ 1 (mod p) for prime p and a ≠ 0
        let a = U32TestFieldElement::from(42u64);
        // For prime modulus p, a^(p-1) should equal 1
        let result = a.pow(2013265920u64); // p - 1
        assert_eq!(result, U32TestFieldElement::one());
    }

    #[test]
    fn field_modular_reduction_on_creation() {
        // Show that values are automatically reduced modulo the field modulus
        let modulus = 2013265921u64;
        let value = modulus + 42;
        let element = U32TestFieldElement::from(value);

        // Should be reduced to 42
        assert_eq!(element.representative(), 42);
    }
}
