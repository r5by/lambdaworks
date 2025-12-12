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

/// MDS (Maximum Distance Separable) matrix error type.
///
/// Used for matrix operations and MDS validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MDSError {
    /// Matrix is not square (rows ≠ cols).
    NotSquare { rows: usize, cols: usize },

    /// Matrix dimensions don't match expected size.
    InvalidDimensions { expected: usize, got: usize },

    /// A submatrix is singular (has zero determinant), so matrix is not MDS.
    SingularSubmatrix,
}