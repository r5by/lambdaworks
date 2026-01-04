use crate::table::Table;
use itertools::Itertools;
use lambdaworks_math::fft::errors::FFTError;
use lambdaworks_math::field::traits::{IsField, IsSubFieldOf};
use lambdaworks_math::{
    field::{element::FieldElement, traits::IsFFTField},
    polynomial::Polynomial,
};
#[cfg(feature = "parallel")]
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};

/// A two-dimensional representation of an execution trace of the STARK
/// protocol.
///
/// For the moment it is mostly a wrapper around the `Table` struct. It is a
/// layer above the raw two-dimensional table, with functionality relevant to the
/// STARK protocol, such as the step size (number of consecutive rows of the table)
/// of the computation being proven.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct TraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E> + IsField,
{
    pub main_table: Table<F>,
    pub aux_table: Table<E>,
    pub num_main_columns: usize,
    pub num_aux_columns: usize,
    pub step_size: usize,
}

impl<F, E> TraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E> + IsFFTField,
{
    pub fn new(
        main_data: Vec<FieldElement<F>>,
        aux_data: Vec<FieldElement<E>>,
        num_main_columns: usize,
        num_aux_columns: usize,
        step_size: usize,
    ) -> Self {
        let main_table = Table::new(main_data, num_main_columns);
        let aux_table = Table::new(aux_data, num_aux_columns);

        Self {
            main_table,
            aux_table,
            num_main_columns,
            num_aux_columns,
            step_size,
        }
    }

    /// Creates a new TraceTable from a one-dimensional array in row major order and the intended width of the table.
    /// Step size is how many are needed to represent a state of the VM
    pub fn new_main(
        main_data: Vec<FieldElement<F>>,
        num_main_columns: usize,
        step_size: usize,
    ) -> Self {
        let num_aux_columns = 0;
        let main_table = Table::new(main_data, num_main_columns);
        let aux_table = Table::new(Vec::new(), num_aux_columns);

        Self {
            main_table,
            aux_table,
            num_main_columns,
            num_aux_columns,
            step_size,
        }
    }

    /// Creates a new TraceTable from its colummns
    /// Step size is how many are needed to represent a state of the VM
    pub fn from_columns(
        main_columns: Vec<Vec<FieldElement<F>>>,
        aux_columns: Vec<Vec<FieldElement<E>>>,
        step_size: usize,
    ) -> Self {
        let num_main_columns = main_columns.len();
        let num_aux_columns = aux_columns.len();

        let main_table = Table::from_columns(main_columns);
        let aux_table = Table::from_columns(aux_columns);

        Self {
            main_table,
            aux_table,
            num_main_columns,
            num_aux_columns,
            step_size,
        }
    }

    pub fn from_columns_main(columns: Vec<Vec<FieldElement<F>>>, step_size: usize) -> Self {
        let num_main_columns = columns.len();
        let num_aux_columns = 0;
        let main_table = Table::from_columns(columns);
        let aux_table = Table::from_columns(Vec::new());

        Self {
            main_table,
            aux_table,
            num_main_columns,
            num_aux_columns,
            step_size,
        }
    }

    pub fn empty() -> Self {
        Self::new(Vec::new(), Vec::new(), 0, 0, 0)
    }

    pub fn is_empty(&self) -> bool {
        self.main_table.width == 0 && self.aux_table.width == 0
    }

    pub fn num_rows(&self) -> usize {
        self.main_table.height
    }

    pub fn num_steps(&self) -> usize {
        debug_assert!((self.main_table.height % self.step_size) == 0);
        self.main_table.height / self.step_size
    }

    /// Given a particular step of the computation represented on the trace,
    /// returns the row of the underlying table.
    pub fn step_to_row(&self, step: usize) -> usize {
        self.step_size * step
    }

    pub fn num_cols(&self) -> usize {
        self.main_table.width + self.aux_table.width
    }

    pub fn columns_main(&self) -> Vec<Vec<FieldElement<F>>> {
        self.main_table.columns()
    }

    pub fn columns_aux(&self) -> Vec<Vec<FieldElement<E>>> {
        self.aux_table.columns()
    }

    /// Given a row and a column index, gives stored value in that position
    pub fn get_main(&self, row: usize, col: usize) -> &FieldElement<F> {
        self.main_table.get(row, col)
    }

    /// Given a row and a column index, gives stored value in that position
    pub fn get_aux(&self, row: usize, col: usize) -> &FieldElement<E> {
        self.aux_table.get(row, col)
    }

    pub fn set_main(&mut self, row: usize, col: usize, value: FieldElement<F>) {
        self.main_table.set(row, col, value);
    }

    pub fn set_aux(&mut self, row: usize, col: usize, value: FieldElement<E>) {
        self.aux_table.set(row, col, value);
    }

    pub fn allocate_with_zeros(
        num_steps: usize,
        num_main_columns: usize,
        num_aux_columns: usize,
        step_size: usize,
    ) -> TraceTable<F, E> {
        let main_data = vec![FieldElement::<F>::zero(); step_size * num_steps * num_main_columns];
        let aux_data = vec![FieldElement::<E>::zero(); step_size * num_steps * num_aux_columns];
        TraceTable::new(
            main_data,
            aux_data,
            num_main_columns,
            num_aux_columns,
            step_size,
        )
    }

    pub fn compute_trace_polys_main<S>(&self) -> Vec<Polynomial<FieldElement<F>>>
    where
        S: IsFFTField + IsSubFieldOf<F>,
        FieldElement<F>: Send + Sync,
    {
        let columns = self.columns_main();
        #[cfg(feature = "parallel")]
        let iter = columns.par_iter();
        #[cfg(not(feature = "parallel"))]
        let iter = columns.iter();

        iter.map(|col| Polynomial::interpolate_fft::<S>(col))
            .collect::<Result<Vec<Polynomial<FieldElement<F>>>, FFTError>>()
            .unwrap()
    }

    pub fn compute_trace_polys_aux<S>(&self) -> Vec<Polynomial<FieldElement<E>>>
    where
        S: IsFFTField + IsSubFieldOf<F>,
        FieldElement<E>: Send + Sync,
    {
        let columns = self.columns_aux();
        #[cfg(feature = "parallel")]
        let iter = columns.par_iter();
        #[cfg(not(feature = "parallel"))]
        let iter = columns.iter();

        iter.map(|col| Polynomial::interpolate_fft::<F>(col))
            .collect::<Result<Vec<Polynomial<FieldElement<E>>>, FFTError>>()
            .unwrap()
    }

    pub fn get_column_main(&self, col_idx: usize) -> Vec<FieldElement<F>> {
        self.main_table.get_column(col_idx)
    }

    pub fn get_column_aux(&self, col_idx: usize) -> Vec<FieldElement<E>> {
        self.aux_table.get_column(col_idx)
    }
}
pub struct LDETraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E> + IsField,
{
    pub(crate) main_table: Table<F>,
    pub(crate) aux_table: Table<E>,
    pub(crate) lde_step_size: usize,
    pub(crate) blowup_factor: usize,
}

impl<F, E> LDETraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E>,
{
    pub fn new(
        main_data: Vec<FieldElement<F>>,
        aux_data: Vec<FieldElement<E>>,
        n_columns: usize,
        trace_step_size: usize,
        blowup_factor: usize,
    ) -> Self {
        let main_table = Table::new(main_data, n_columns);
        let aux_table = Table::new(aux_data, n_columns);
        let lde_step_size = trace_step_size * blowup_factor;

        Self {
            main_table,
            aux_table,
            lde_step_size,
            blowup_factor,
        }
    }

    pub fn from_columns(
        main_columns: Vec<Vec<FieldElement<F>>>,
        aux_columns: Vec<Vec<FieldElement<E>>>,
        trace_step_size: usize,
        blowup_factor: usize,
    ) -> Self {
        let main_table = Table::from_columns(main_columns);
        let aux_table = Table::from_columns(aux_columns);
        let lde_step_size = trace_step_size * blowup_factor;

        Self {
            main_table,
            aux_table,
            lde_step_size,
            blowup_factor,
        }
    }

    pub fn num_cols(&self) -> usize {
        self.main_table.width + self.aux_table.width
    }

    pub fn num_rows(&self) -> usize {
        self.main_table.height
    }

    pub fn get_main_row(&self, row_idx: usize) -> &[FieldElement<F>] {
        self.main_table.get_row(row_idx)
    }

    pub fn get_aux_row(&self, row_idx: usize) -> &[FieldElement<E>] {
        self.aux_table.get_row(row_idx)
    }

    pub fn get_main(&self, row: usize, col: usize) -> &FieldElement<F> {
        self.main_table.get(row, col)
    }

    pub fn get_aux(&self, row: usize, col: usize) -> &FieldElement<E> {
        self.aux_table.get(row, col)
    }

    pub fn num_steps(&self) -> usize {
        debug_assert!((self.main_table.height % self.lde_step_size) == 0);
        self.main_table.height / self.lde_step_size
    }

    pub fn step_to_row(&self, step: usize) -> usize {
        self.lde_step_size * step
    }
}

/// Given a slice of trace polynomials, an evaluation point `x`, the frame offsets
/// corresponding to the computation of the transitions, and a primitive root,
/// outputs the trace evaluations of each trace polynomial over the values used to
/// compute a transition.
/// Example: For a simple Fibonacci computation, if t(x) is the trace polynomial of
/// the computation, this will output evaluations t(x), t(g * x), t(g^2 * z).
pub fn get_trace_evaluations<F, E>(
    main_trace_polys: &[Polynomial<FieldElement<F>>],
    aux_trace_polys: &[Polynomial<FieldElement<E>>],
    x: &FieldElement<E>,
    frame_offsets: &[usize],
    primitive_root: &FieldElement<F>,
    step_size: usize,
) -> Table<E>
where
    F: IsSubFieldOf<E>,
    E: IsField,
{
    let evaluation_points = frame_offsets
        .iter()
        .flat_map(|offset| {
            let exponents_range_start = offset * step_size;
            let exponents_range_end = (offset + 1) * step_size;
            (exponents_range_start..exponents_range_end).collect_vec()
        })
        .map(|exponent| primitive_root.pow(exponent) * x)
        .collect_vec();

    let main_evaluations = evaluation_points
        .iter()
        .map(|eval_point| {
            main_trace_polys
                .iter()
                .map(|main_poly| main_poly.evaluate(eval_point))
                .collect_vec()
        })
        .collect_vec();

    let aux_evaluations = evaluation_points
        .iter()
        .map(|eval_point| {
            aux_trace_polys
                .iter()
                .map(|aux_poly| aux_poly.evaluate(eval_point))
                .collect_vec()
        })
        .collect_vec();

    debug_assert_eq!(main_evaluations.len(), aux_evaluations.len());
    let mut main_evaluations = main_evaluations;
    let mut table_data = Vec::new();
    for (main_row, aux_row) in main_evaluations.iter_mut().zip(aux_evaluations) {
        main_row.extend_from_slice(&aux_row);
        table_data.extend_from_slice(main_row);
    }

    let main_trace_width = main_trace_polys.len();
    let aux_trace_width = aux_trace_polys.len();
    let table_width = main_trace_width + aux_trace_width;

    Table::new(table_data, table_width)
}

pub fn columns2rows<F>(columns: Vec<Vec<F>>) -> Vec<Vec<F>>
where
    F: Clone,
{
    let num_rows = columns[0].len();
    let num_cols = columns.len();

    (0..num_rows)
        .map(|row_index| {
            (0..num_cols)
                .map(|col_index| columns[col_index][row_index].clone())
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use lambdaworks_math::field::{element::FieldElement, fields::u64_prime_field::U64PrimeField};

    type FE17 = FieldElement<U64PrimeField<17>>;

    #[test]
    fn test_trace_table_all_methods() {
        // Test 1: new() - Create trace table with main and aux data
        // Main: 2 columns, 4 rows = 8 elements
        // Aux: 1 column, 4 rows = 4 elements
        let main_data: Vec<FE17> = (1..=8).map(FE17::from).collect();
        let aux_data: Vec<FE17> = (10..=13).map(FE17::from).collect();
        let trace = TraceTable::new(main_data.clone(), aux_data.clone(), 2, 1, 2);

        assert_eq!(trace.num_main_columns, 2);
        assert_eq!(trace.num_aux_columns, 1);
        assert_eq!(trace.step_size, 2);

        // Test 2: num_rows() - Get total number of rows
        assert_eq!(trace.num_rows(), 4);

        // Test 3: num_cols() - Get total column count (main + aux)
        assert_eq!(trace.num_cols(), 3);

        // Test 4: num_steps() - Get number of steps
        assert_eq!(trace.num_steps(), 2); // 4 rows / step_size 2 = 2 steps

        // Test 5: step_to_row() - Convert step number to row index
        assert_eq!(trace.step_to_row(0), 0);
        assert_eq!(trace.step_to_row(1), 2);

        // Test 6: get_main() - Get specific main element
        assert_eq!(trace.get_main(0, 0), &FE17::from(1));
        assert_eq!(trace.get_main(0, 1), &FE17::from(2));
        assert_eq!(trace.get_main(1, 0), &FE17::from(3));
        assert_eq!(trace.get_main(3, 1), &FE17::from(8));

        // Test 7: get_aux() - Get specific aux element
        assert_eq!(trace.get_aux(0, 0), &FE17::from(10));
        assert_eq!(trace.get_aux(1, 0), &FE17::from(11));
        assert_eq!(trace.get_aux(3, 0), &FE17::from(13));

        // Test 8: set_main() - Modify main element
        let mut mutable_trace = trace.clone();
        mutable_trace.set_main(1, 1, FE17::from(99));
        assert_eq!(mutable_trace.get_main(1, 1), &FE17::from(99));

        // Test 9: set_aux() - Modify aux element
        mutable_trace.set_aux(2, 0, FE17::from(88));
        assert_eq!(mutable_trace.get_aux(2, 0), &FE17::from(88));

        // Test 10: columns_main() - Get all main columns
        let main_cols = trace.columns_main();
        assert_eq!(main_cols.len(), 2);
        assert_eq!(main_cols[0], vec![FE17::from(1), FE17::from(3), FE17::from(5), FE17::from(7)]);
        assert_eq!(main_cols[1], vec![FE17::from(2), FE17::from(4), FE17::from(6), FE17::from(8)]);

        // Test 11: columns_aux() - Get all aux columns
        let aux_cols = trace.columns_aux();
        assert_eq!(aux_cols.len(), 1);
        assert_eq!(aux_cols[0], vec![FE17::from(10), FE17::from(11), FE17::from(12), FE17::from(13)]);

        // Test 12: get_column_main() - Get specific main column
        let main_col_0 = trace.get_column_main(0);
        assert_eq!(main_col_0, vec![FE17::from(1), FE17::from(3), FE17::from(5), FE17::from(7)]);

        // Test 13: get_column_aux() - Get specific aux column
        let aux_col_0 = trace.get_column_aux(0);
        assert_eq!(aux_col_0, vec![FE17::from(10), FE17::from(11), FE17::from(12), FE17::from(13)]);

        // Test 14: new_main() - Create trace with only main columns
        let main_only_data: Vec<FE17> = (1..=8).map(FE17::from).collect();
        let main_only_trace: TraceTable<U64PrimeField<17>, U64PrimeField<17>> =
            TraceTable::new_main(main_only_data, 2, 1);
        assert_eq!(main_only_trace.num_main_columns, 2);
        assert_eq!(main_only_trace.num_aux_columns, 0);
        assert_eq!(main_only_trace.num_rows(), 4);
        assert_eq!(main_only_trace.columns_aux().len(), 0);

        // Test 15: from_columns() - Create from column vectors
        let col0 = vec![FE17::from(1), FE17::from(2)];
        let col1 = vec![FE17::from(3), FE17::from(4)];
        let aux_col = vec![FE17::from(10), FE17::from(20)];
        let from_cols_trace = TraceTable::from_columns(
            vec![col0, col1],
            vec![aux_col],
            1
        );
        assert_eq!(from_cols_trace.num_rows(), 2);
        assert_eq!(from_cols_trace.num_main_columns, 2);
        assert_eq!(from_cols_trace.num_aux_columns, 1);
        assert_eq!(from_cols_trace.get_main(0, 0), &FE17::from(1));
        assert_eq!(from_cols_trace.get_aux(1, 0), &FE17::from(20));

        // Test 16: from_columns_main() - Create from main columns only
        let main_col0 = vec![FE17::from(5), FE17::from(6), FE17::from(7)];
        let main_col1 = vec![FE17::from(8), FE17::from(9), FE17::from(10)];
        let main_cols_trace: TraceTable<U64PrimeField<17>, U64PrimeField<17>> =
            TraceTable::from_columns_main(vec![main_col0, main_col1], 1);
        assert_eq!(main_cols_trace.num_rows(), 3);
        assert_eq!(main_cols_trace.num_main_columns, 2);
        assert_eq!(main_cols_trace.num_aux_columns, 0);
        assert_eq!(main_cols_trace.get_main(2, 1), &FE17::from(10));

        // Test 17: empty() - Create empty trace table
        let empty_trace = TraceTable::<U64PrimeField<17>, U64PrimeField<17>>::empty();
        assert_eq!(empty_trace.num_rows(), 0);
        assert_eq!(empty_trace.num_cols(), 0);

        // Test 18: is_empty() - Check if trace is empty
        assert!(empty_trace.is_empty());
        assert!(!trace.is_empty());

        // Test 19: allocate_with_zeros() - Allocate trace filled with zeros
        let zero_trace = TraceTable::<U64PrimeField<17>, U64PrimeField<17>>::allocate_with_zeros(
            3, // num_steps
            2, // num_main_columns
            1, // num_aux_columns
            2, // step_size
        );
        assert_eq!(zero_trace.num_rows(), 6); // 3 steps * 2 step_size
        assert_eq!(zero_trace.num_main_columns, 2);
        assert_eq!(zero_trace.num_aux_columns, 1);
        assert_eq!(zero_trace.get_main(0, 0), &FE17::zero());
        assert_eq!(zero_trace.get_aux(5, 0), &FE17::zero());

        // Test 20: compute_trace_polys_main() - Interpolate main columns as polynomials
        // Create a simple power-of-2 length trace for FFT
        let simple_main_data: Vec<FE17> = vec![
            FE17::from(1), FE17::from(2),
            FE17::from(3), FE17::from(4),
            FE17::from(5), FE17::from(6),
            FE17::from(7), FE17::from(8),
        ];
        let simple_trace: TraceTable<U64PrimeField<17>, U64PrimeField<17>> =
            TraceTable::new_main(simple_main_data, 1, 1);
        let main_polys = simple_trace.compute_trace_polys_main::<U64PrimeField<17>>();

        assert_eq!(main_polys.len(), 1); // One polynomial per main column
        // Verify polynomial evaluation at index 0 gives original value
        let w = FE17::from(9u64); // 8-th root of unity derived from TWO_ADIC root （=3 in F_17)
        let mut x = FE17::one();
        for (i, y) in (1u64..=8u64).enumerate() {
            assert_eq!(main_polys[0].evaluate(&x), FE17::from(y));
            x *= w;
        }

        // Test 21: compute_trace_polys_aux() - Interpolate aux columns as polynomials
        let simple_aux_data: Vec<FE17> = vec![
            FE17::from(10), FE17::from(11),
            FE17::from(12), FE17::from(13),
        ];
        let trace_with_aux = TraceTable::new(
            vec![FE17::from(1), FE17::from(2), FE17::from(3), FE17::from(4)],
            simple_aux_data,
            1, // 1 main column
            1, // 1 aux column
            1, // step_size
        );
        let aux_polys = trace_with_aux.compute_trace_polys_aux::<U64PrimeField<17>>();
        assert_eq!(aux_polys.len(), 1); // One polynomial per aux column
        let w2 = FE17::from(13u64);
        x = FE17::one();
        for (_, y) in (10u64..=13u64).enumerate() {
            assert_eq!(aux_polys[0].evaluate(&x), FE17::from(y));
            x *= w2;
        }
    }

    #[test]
    fn test_lde_trace_table_all_methods() {
        // Test 1: new() - Create LDE trace table from flattened data (presumably in
        // column-major order)
        // Main: 2 columns, 8 rows = 16 elements
        let main_data: Vec<FE17> = (1..=16).map(FE17::from).collect();
        // Aux: 2 columns, 8 rows = 16 elements (to match main row count)
        let aux_data: Vec<FE17> = (20..=35).map(FE17::from).collect();

        let lde_trace = LDETraceTable::new(
            main_data.clone(),
            aux_data.clone(),
            2,  // n_columns (for both main and aux in this constructor)
            2,  // trace_step_size
            2,  // blowup_factor
        );

        // Verify lde_step_size is computed correctly
        assert_eq!(lde_trace.lde_step_size, 4); // trace_step_size * blowup_factor = 2 * 2
        assert_eq!(lde_trace.blowup_factor, 2);

        // Test 2: num_rows() - Get total number of rows
        assert_eq!(lde_trace.num_rows(), 8);

        // Test 3: num_cols() - Get total column count
        assert_eq!(lde_trace.num_cols(), 4); // 2 main + 2 aux

        // Test 4: num_steps() - Get number of steps
        assert_eq!(lde_trace.num_steps(), 2); // 8 rows / lde_step_size 4 = 2 steps

        // Test 5: step_to_row() - Convert step index to row index
        assert_eq!(lde_trace.step_to_row(0), 0);
        assert_eq!(lde_trace.step_to_row(1), 4);  //step#1 starts at the row#4

        // Test 6: get_main() - Get specific main element
        assert_eq!(lde_trace.get_main(0, 0), &FE17::from(1));
        assert_eq!(lde_trace.get_main(0, 1), &FE17::from(2));
        assert_eq!(lde_trace.get_main(7, 0), &FE17::from(15));
        assert_eq!(lde_trace.get_main(7, 1), &FE17::from(16));

        // Test 7: get_aux() - Get specific aux element
        assert_eq!(lde_trace.get_aux(0, 0), &FE17::from(20));
        assert_eq!(lde_trace.get_aux(0, 1), &FE17::from(21));
        assert_eq!(lde_trace.get_aux(7, 0), &FE17::from(34));
        assert_eq!(lde_trace.get_aux(7, 1), &FE17::from(35));

        // Test 8: get_main_row() - Get entire main row
        let main_row_0 = lde_trace.get_main_row(0);
        assert_eq!(main_row_0, &[FE17::from(1), FE17::from(2)]);

        let main_row_3 = lde_trace.get_main_row(3);
        assert_eq!(main_row_3, &[FE17::from(7), FE17::from(8)]);

        // Test 9: get_aux_row() - Get entire aux row
        let aux_row_0 = lde_trace.get_aux_row(0);
        assert_eq!(aux_row_0, &[FE17::from(20), FE17::from(21)]);

        let aux_row_5 = lde_trace.get_aux_row(5);
        assert_eq!(aux_row_5, &[FE17::from(30), FE17::from(31)]);

        // Test 10: from_columns() - Create LDE trace from column vectors
        let main_col0: Vec<FE17> = (0..8).map(|i| FE17::from(i * 2)).collect();
        let main_col1: Vec<FE17> = (0..8).map(|i| FE17::from(i * 2 + 1)).collect();
        let aux_col0: Vec<FE17> = (0..8).map(|i| FE17::from(100 + i)).collect();

        let lde_from_cols = LDETraceTable::from_columns(
            vec![main_col0, main_col1],
            vec![aux_col0],
            2,  // trace_step_size
            4,  // blowup_factor
        );

        assert_eq!(lde_from_cols.lde_step_size, 8); // 2 * 4
        assert_eq!(lde_from_cols.num_rows(), 8);
        assert_eq!(lde_from_cols.num_cols(), 3); // 2 main + 1 aux
        assert_eq!(lde_from_cols.num_steps(), 1); // 8 rows / 8 lde_step_size = 1 step

        // Verify data is correctly stored in column-major to row-major conversion
        assert_eq!(lde_from_cols.get_main(0, 0), &FE17::from(0));
        assert_eq!(lde_from_cols.get_main(0, 1), &FE17::from(1));
        assert_eq!(lde_from_cols.get_main(4, 0), &FE17::from(8));
        assert_eq!(lde_from_cols.get_main(4, 1), &FE17::from(9));
        assert_eq!(lde_from_cols.get_aux(3, 0), &FE17::from(103));

        // Test 11: Verify step_to_row() works correctly with different step sizes
        let lde_large_step: LDETraceTable<U64PrimeField<17>, U64PrimeField<17>> =
            LDETraceTable::from_columns(
                vec![vec![FE17::zero(); 16], vec![FE17::one(); 16]],
                vec![],
                4,  // trace_step_size
                2,  // blowup_factor
            );

        assert_eq!(lde_large_step.lde_step_size, 8); // 4 * 2
        assert_eq!(lde_large_step.num_steps(), 2); // 16 / 8
        assert_eq!(lde_large_step.step_to_row(0), 0);
        assert_eq!(lde_large_step.step_to_row(1), 8);

        // Test 12: Empty auxiliary columns
        let lde_no_aux: LDETraceTable<U64PrimeField<17>, U64PrimeField<17>> =
            LDETraceTable::from_columns(
                vec![vec![FE17::from(1), FE17::from(2), FE17::from(3), FE17::from(4)]],
                vec![],
                2,  // trace_step_size
                2,  // blowup_factor
            );

        assert_eq!(lde_no_aux.num_cols(), 1); // Only main columns
        assert_eq!(lde_no_aux.num_rows(), 4);
        assert_eq!(lde_no_aux.get_main(2, 0), &FE17::from(3));
    }

    #[test]
    fn test_get_trace_evaluations() {
        // Test the get_trace_evaluations function which evaluates trace polynomials
        // at specific points to compute transition evaluations

        // Create simple trace polynomials for testing
        // We'll create 2 main polynomials and 1 aux polynomial

        // Main polynomial 1: f(x) = 1 + 2x (coefficients [1, 2])
        let main_poly1 = Polynomial::new(&[FE17::from(1), FE17::from(2)]);

        // Main polynomial 2: f(x) = 3 + 4x (coefficients [3, 4])
        let main_poly2 = Polynomial::new(&[FE17::from(3), FE17::from(4)]);

        // Aux polynomial: f(x) = 5 + 6x (coefficients [5, 6])
        let aux_poly = Polynomial::new(&[FE17::from(5), FE17::from(6)]);

        let main_trace_polys = vec![main_poly1, main_poly2];
        let aux_trace_polys = vec![aux_poly];

        // Evaluation point
        let x = FE17::from(2);

        // Frame offsets: [0, 1] means we'll evaluate at steps 0 and 1
        let frame_offsets = vec![0, 1];

        // Primitive root (using 1 for simplicity in this test)
        let primitive_root = FE17::one();

        // Step size
        let step_size = 1;

        // Call the function
        let result = get_trace_evaluations(
            &main_trace_polys,
            &aux_trace_polys,
            &x,
            &frame_offsets,
            &primitive_root,
            step_size,
        );

        // Verify the result table structure
        // With 2 frame offsets and step_size 1, we should have 2 rows
        // With 2 main polys + 1 aux poly = 3 columns
        assert_eq!(result.height, 2);
        assert_eq!(result.width, 3);

        // Verify evaluations at offset 0, step 0:
        // primitive_root^0 * x = 1 * 2 = 2
        // main_poly1(2) = 1 + 2*2 = 5
        // main_poly2(2) = 3 + 4*2 = 11
        // aux_poly(2) = 5 + 6*2 = 17 = 0 (mod 17)
        assert_eq!(result.get(0, 0), &FE17::from(5));  // main_poly1 evaluation
        assert_eq!(result.get(0, 1), &FE17::from(11)); // main_poly2 evaluation
        assert_eq!(result.get(0, 2), &FE17::zero());   // aux_poly evaluation (17 mod 17 = 0)

        // Verify evaluations at offset 1, step 0:
        // primitive_root^1 * x = 1 * 2 = 2 (same as offset 0 since primitive_root = 1)
        assert_eq!(result.get(1, 0), &FE17::from(5));  // Same evaluations
        assert_eq!(result.get(1, 1), &FE17::from(11));
        assert_eq!(result.get(1, 2), &FE17::zero());

        // Test with different primitive root for variety
        let primitive_root_2 = FE17::from(2);
        let x_2 = FE17::from(3);
        let frame_offsets_2 = vec![0, 1];

        let result2 = get_trace_evaluations(
            &main_trace_polys,
            &aux_trace_polys,
            &x_2,
            &frame_offsets_2,
            &primitive_root_2,
            step_size,
        );

        // At offset 0: primitive_root^0 * x = 1 * 3 = 3
        // main_poly1(3) = 1 + 2*3 = 7
        assert_eq!(result2.get(0, 0), &FE17::from(7));

        // At offset 1: primitive_root^1 * x = 2 * 3 = 6
        // main_poly1(6) = 1 + 2*6 = 13
        assert_eq!(result2.get(1, 0), &FE17::from(13));

        // Test with step_size > 1
        let step_size_2 = 2;
        let frame_offsets_3 = vec![0]; // Single offset

        let result3 = get_trace_evaluations(
            &main_trace_polys,
            &aux_trace_polys,
            &FE17::from(1),
            &frame_offsets_3,
            &primitive_root,
            step_size_2,
        );

        // With step_size=2 and 1 offset, we should have 2 rows
        // (one for each step within the offset range)
        assert_eq!(result3.height, 2);
        assert_eq!(result3.width, 3);

        // Test with empty auxiliary polynomials
        let result4 = get_trace_evaluations(
            &main_trace_polys,
            &[],  // No aux polynomials
            &FE17::from(1),
            &vec![0],
            &primitive_root,
            1,
        );

        // Should have only 2 columns (main polynomials only)
        assert_eq!(result4.width, 2);
        assert_eq!(result4.height, 1);
    }

    #[test]
    fn test_columns2rows() {
        // Test the columns2rows utility function which transposes
        // column-major data to row-major data

        // Test 1: Basic 3x2 matrix (3 columns, 2 rows)
        // Columns:
        // Col 0: [1, 4]
        // Col 1: [2, 5]
        // Col 2: [3, 6]
        // Should become rows:
        // Row 0: [1, 2, 3]
        // Row 1: [4, 5, 6]
        let col0 = vec![FE17::from(1), FE17::from(4)];
        let col1 = vec![FE17::from(2), FE17::from(5)];
        let col2 = vec![FE17::from(3), FE17::from(6)];
        let columns = vec![col0, col1, col2];

        let rows = columns2rows(columns);

        assert_eq!(rows.len(), 2); // 2 rows
        assert_eq!(rows[0].len(), 3); // 3 elements per row

        // Verify first row
        assert_eq!(rows[0][0], FE17::from(1));
        assert_eq!(rows[0][1], FE17::from(2));
        assert_eq!(rows[0][2], FE17::from(3));

        // Verify second row
        assert_eq!(rows[1][0], FE17::from(4));
        assert_eq!(rows[1][1], FE17::from(5));
        assert_eq!(rows[1][2], FE17::from(6));

        // Test 2: Single column
        let single_col = vec![vec![FE17::from(10), FE17::from(20), FE17::from(30)]];
        let single_rows = columns2rows(single_col);

        assert_eq!(single_rows.len(), 3); // 3 rows
        assert_eq!(single_rows[0].len(), 1); // 1 element per row
        assert_eq!(single_rows[0][0], FE17::from(10));
        assert_eq!(single_rows[1][0], FE17::from(20));
        assert_eq!(single_rows[2][0], FE17::from(30));

        // Test 3: Single row (multiple columns with 1 element each)
        let multi_col_single_row = vec![
            vec![FE17::from(1)],
            vec![FE17::from(2)],
            vec![FE17::from(3)],
            vec![FE17::from(4)],
        ];
        let single_row_result = columns2rows(multi_col_single_row);

        assert_eq!(single_row_result.len(), 1); // 1 row
        assert_eq!(single_row_result[0].len(), 4); // 4 elements
        assert_eq!(single_row_result[0], vec![
            FE17::from(1),
            FE17::from(2),
            FE17::from(3),
            FE17::from(4),
        ]);

        // Test 4: Larger matrix (4 columns x 3 rows)
        let large_columns = vec![
            vec![FE17::from(1), FE17::from(5), FE17::from(9)],
            vec![FE17::from(2), FE17::from(6), FE17::from(10)],
            vec![FE17::from(3), FE17::from(7), FE17::from(11)],
            vec![FE17::from(4), FE17::from(8), FE17::from(12)],
        ];
        let large_rows = columns2rows(large_columns);

        assert_eq!(large_rows.len(), 3);
        assert_eq!(large_rows[0], vec![FE17::from(1), FE17::from(2), FE17::from(3), FE17::from(4)]);
        assert_eq!(large_rows[1], vec![FE17::from(5), FE17::from(6), FE17::from(7), FE17::from(8)]);
        assert_eq!(large_rows[2], vec![FE17::from(9), FE17::from(10), FE17::from(11), FE17::from(12)]);

        // Test 5: Square matrix (3x3)
        let square_cols = vec![
            vec![FE17::from(1), FE17::from(4), FE17::from(7)],
            vec![FE17::from(2), FE17::from(5), FE17::from(8)],
            vec![FE17::from(3), FE17::from(6), FE17::from(9)],
        ];
        let square_rows = columns2rows(square_cols);

        assert_eq!(square_rows.len(), 3);
        assert_eq!(square_rows[0], vec![FE17::from(1), FE17::from(2), FE17::from(3)]);
        assert_eq!(square_rows[1], vec![FE17::from(4), FE17::from(5), FE17::from(6)]);
        assert_eq!(square_rows[2], vec![FE17::from(7), FE17::from(8), FE17::from(9)]);

        // Test 6: Verify it works with generic types (using u32 instead of field elements)
        let int_columns = vec![
            vec![1_u32, 4],
            vec![2_u32, 5],
            vec![3_u32, 6],
        ];
        let int_rows = columns2rows(int_columns);

        assert_eq!(int_rows.len(), 2);
        assert_eq!(int_rows[0], vec![1_u32, 2, 3]);
        assert_eq!(int_rows[1], vec![4_u32, 5, 6]);
    }
}
