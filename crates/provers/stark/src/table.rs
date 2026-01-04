use crate::frame::Frame;
use lambdaworks_math::field::{
    element::FieldElement,
    traits::{IsField, IsSubFieldOf},
};

/// A two-dimensional Table holding field elements, arranged in a row-major order.
/// This is the basic underlying data structure used for any two-dimensional component in the
/// the STARK protocol implementation, such as the `TraceTable` and the `EvaluationFrame`.
/// Since this struct is a representation of a two-dimensional table, all rows should have the same
/// length.
#[derive(Clone, Default, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Table<F: IsField> {
    pub data: Vec<FieldElement<F>>,
    pub width: usize, // Number of columns
    pub height: usize, // Number of rows
}

impl<'t, F: IsField> Table<F> {
    /// Crates a new Table instance from a one-dimensional array in row major order
    /// and the intended width of the table.
    pub fn new(data: Vec<FieldElement<F>>, width: usize) -> Self {
        // Check if the intented width is 0, used for creating an empty table.
        if width == 0 {
            return Self {
                data: Vec::new(),
                width,
                height: 0,
            };
        }

        // Check that the one-dimensional data makes sense to be interpreted as a 2D one.
        debug_assert!(crate::debug::validate_2d_structure(&data, width));
        let height = data.len() / width;

        Self {
            data,
            width,
            height,
        }
    }

    /// Creates a Table instance from a vector of the intended columns.
    pub fn from_columns(columns: Vec<Vec<FieldElement<F>>>) -> Self {
        if columns.is_empty() {
            return Self::new(Vec::new(), 0);
        }
        let height = columns[0].len();

        // Check that all columns have the same length for integrity
        debug_assert!(columns.iter().all(|c| c.len() == height));

        let width = columns.len();
        let mut data = Vec::with_capacity(width * height);

        for row_idx in 0..height {
            for column in columns.iter() {
                data.push(column[row_idx].clone());
            }
        }

        Self::new(data, width)
    }

    /// Returns a vector of vectors of field elements representing the table rows
    pub fn rows(&self) -> Vec<Vec<FieldElement<F>>> {
        self.data.chunks(self.width).map(|r| r.to_vec()).collect()
    }

    /// Given a row index, returns a reference to that row as a slice of field elements.
    pub fn get_row(&self, row_idx: usize) -> &[FieldElement<F>] {
        let row_offset = row_idx * self.width;
        &self.data[row_offset..row_offset + self.width]
    }

    /// Given a slice of field elements representing a row, appends it to
    /// the end of the table.
    pub fn append_row(&mut self, row: &[FieldElement<F>]) {
        debug_assert_eq!(row.len(), self.width);
        self.data.extend_from_slice(row);
        self.height += 1
    }

    /// Returns a reference to the last row of the table
    pub fn last_row(&self) -> &[FieldElement<F>] {
        self.get_row(self.height - 1)
    }

    /// Returns a vector of vectors of field elements representing the table
    /// columns
    pub fn columns(&self) -> Vec<Vec<FieldElement<F>>> {
        (0..self.width)
            .map(|col_idx| {
                (0..self.height)
                    .map(|row_idx| self.data[row_idx * self.width + col_idx].clone())
                    .collect()
            })
            .collect()
    }

    pub fn get_column(&self, col_idx: usize) -> Vec<FieldElement<F>> {
        (0..self.height)
            .map(|row_idx| self.data[row_idx * self.width + col_idx].clone())
            .collect()
    }

    /// Given row and column indexes, returns the stored field element in that position of the table.
    pub fn get(&self, row: usize, col: usize) -> &FieldElement<F> {
        let idx = row * self.width + col;
        &self.data[idx]
    }

    pub fn set(&mut self, row: usize, col: usize, value: FieldElement<F>) {
        let idx = row * self.width + col;
        self.data[idx] = value;
    }

    /// Given a step size, converts the given table into a `Frame`.
    pub fn into_frame(&'t self, main_trace_columns: usize, step_size: usize) -> Frame<'t, F, F> {
        debug_assert!(self.height % step_size == 0);
        let steps = (0..self.height)
            .step_by(step_size)
            .map(|initial_row_idx| {
                let end_row_idx = initial_row_idx + step_size;

                let mut step_main_data: Vec<&'t [FieldElement<F>]> = Vec::new();
                let mut step_aux_data: Vec<&'t [FieldElement<F>]> = Vec::new();

                (initial_row_idx..end_row_idx).for_each(|row_idx| {
                    let row = self.get_row(row_idx);
                    step_main_data.push(&row[..main_trace_columns]);
                    step_aux_data.push(&row[main_trace_columns..]);
                });

                TableView::new(step_main_data, step_aux_data)
            })
            .collect();

        Frame::new(steps)
    }
}

/// A view of a contiguous subset of rows of a table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableView<'t, F, E>
where
    E: IsField,
    F: IsSubFieldOf<E>,  //bug (typo) fix
{
    pub data: Vec<&'t [FieldElement<F>]>,
    pub aux_data: Vec<&'t [FieldElement<E>]>,
}

impl<'t, F, E> TableView<'t, F, E>
where
    E: IsField,
    F: IsSubFieldOf<E>,
{
    pub fn new(data: Vec<&'t [FieldElement<F>]>, aux_data: Vec<&'t [FieldElement<E>]>) -> Self {
        Self { data, aux_data }
    }

    pub fn get_main_evaluation_element(&self, row: usize, col: usize) -> &FieldElement<F> {
        &self.data[row][col]
    }

    pub fn get_aux_evaluation_element(&self, row: usize, col: usize) -> &FieldElement<E> {
        &self.aux_data[row][col]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lambdaworks_math::field::{element::FieldElement, fields::u64_prime_field::U64PrimeField};

    type FE17 = FieldElement<U64PrimeField<17>>;

    #[test]
    fn test_table_all_methods() {
        // Test 1: Create table using new() with row-major data
        // Table layout (3 rows x 2 columns):
        // [1, 2]
        // [3, 4]
        // [5, 6]
        let data: Vec<FE17> = (1..=6).map(FE17::from).collect();
        let table = Table::new(data, 2);

        assert_eq!(table.width, 2);
        assert_eq!(table.height, 3);

        // Test 2: get() - Get specific element
        assert_eq!(table.get(0, 0), &FE17::from(1));
        assert_eq!(table.get(0, 1), &FE17::from(2));
        assert_eq!(table.get(1, 0), &FE17::from(3));
        assert_eq!(table.get(2, 1), &FE17::from(6));

        // Test 3: get_row() - Get specific row
        let row0 = table.get_row(0);
        assert_eq!(row0, &[FE17::from(1), FE17::from(2)]);
        let row2 = table.get_row(2);
        assert_eq!(row2, &[FE17::from(5), FE17::from(6)]);

        // Test 4: last_row() - Get the last row
        let last = table.last_row();
        assert_eq!(last, &[FE17::from(5), FE17::from(6)]);

        // Test 5: rows() - Get all rows
        let all_rows = table.rows();
        assert_eq!(all_rows.len(), 3);
        assert_eq!(all_rows[0], vec![FE17::from(1), FE17::from(2)]);
        assert_eq!(all_rows[1], vec![FE17::from(3), FE17::from(4)]);
        assert_eq!(all_rows[2], vec![FE17::from(5), FE17::from(6)]);

        // Test 6: get_column() - Get specific column
        let col0 = table.get_column(0);
        assert_eq!(col0, vec![FE17::from(1), FE17::from(3), FE17::from(5)]);
        let col1 = table.get_column(1);
        assert_eq!(col1, vec![FE17::from(2), FE17::from(4), FE17::from(6)]);

        // Test 7: columns() - Get all columns
        let all_cols = table.columns();
        assert_eq!(all_cols.len(), 2);
        assert_eq!(all_cols[0], vec![FE17::from(1), FE17::from(3), FE17::from(5)]);
        assert_eq!(all_cols[1], vec![FE17::from(2), FE17::from(4), FE17::from(6)]);

        // Test 8: set() - Modify an element
        let mut mutable_table = table.clone();
        mutable_table.set(1, 1, FE17::from(99));
        assert_eq!(mutable_table.get(1, 1), &FE17::from(99));
        assert_eq!(mutable_table.get(1, 0), &FE17::from(3)); // Other elements unchanged

        // Test 9: append_row() - Add a new row
        let new_row = vec![FE17::from(7), FE17::from(8)];
        mutable_table.append_row(&new_row);
        assert_eq!(mutable_table.height, 4);
        assert_eq!(mutable_table.last_row(), &[FE17::from(7), FE17::from(8)]);

        // Test 10: from_columns() - Create table from columns
        let col_a = vec![FE17::from(10), FE17::from(20), FE17::from(30)];
        let col_b = vec![FE17::from(11), FE17::from(21), FE17::from(31)];
        let col_c = vec![FE17::from(12), FE17::from(22), FE17::from(32)];
        let columns_table = Table::from_columns(vec![col_a, col_b, col_c]);

        assert_eq!(columns_table.width, 3);
        assert_eq!(columns_table.height, 3);
        // Verify the data is in row-major order
        assert_eq!(columns_table.get(0, 0), &FE17::from(10));
        assert_eq!(columns_table.get(0, 1), &FE17::from(11));
        assert_eq!(columns_table.get(0, 2), &FE17::from(12));
        assert_eq!(columns_table.get(1, 0), &FE17::from(20));
        assert_eq!(columns_table.get(2, 2), &FE17::from(32));

        // Test 11: into_frame() - Convert table to Frame
        // Create a 4x3 table (4 rows, 3 columns) where first 2 columns are main, last is aux
        let frame_data: Vec<FE17> = (1..=12).map(FE17::from).collect();
        let frame_table = Table::new(frame_data, 3);
        let frame = frame_table.into_frame(2, 2); // main_trace_columns=2, step_size=2

        // Should create 2 steps (4 rows / step_size 2)
        assert_eq!(frame.get_evaluation_step(0).data.len(), 2); // 2 rows per step
        assert_eq!(frame.get_evaluation_step(1).data.len(), 2);

        // First step, first row should have main data [1, 2] and aux data [3]
        let step0 = frame.get_evaluation_step(0);
        assert_eq!(step0.get_main_evaluation_element(0, 0), &FE17::from(1));
        assert_eq!(step0.get_main_evaluation_element(0, 1), &FE17::from(2));
        assert_eq!(step0.get_aux_evaluation_element(0, 0), &FE17::from(3));

        // First step, second row should have main data [4, 5] and aux data [6]
        assert_eq!(step0.get_main_evaluation_element(1, 0), &FE17::from(4));
        assert_eq!(step0.get_main_evaluation_element(1, 1), &FE17::from(5));
        assert_eq!(step0.get_aux_evaluation_element(1, 0), &FE17::from(6));

        // Test 12: Empty table creation
        let empty_table = Table::<U64PrimeField<17>>::new(Vec::new(), 0);
        assert_eq!(empty_table.width, 0);
        assert_eq!(empty_table.height, 0);
        assert_eq!(empty_table.data.len(), 0);
    }

    #[test]
    fn test_table_view_all_methods() {
        // Create some test data for main and aux traces
        // We'll create slices that represent rows from a hypothetical trace

        // Main trace data: simulate 3 rows with 2 columns each
        let main_row0 = vec![FE17::from(1), FE17::from(2)];
        let main_row1 = vec![FE17::from(3), FE17::from(4)];
        let main_row2 = vec![FE17::from(5), FE17::from(6)];

        // Aux trace data: simulate 3 rows with 2 columns each
        let aux_row0 = vec![FE17::from(10), FE17::from(11)];
        let aux_row1 = vec![FE17::from(12), FE17::from(13)];
        let aux_row2 = vec![FE17::from(14), FE17::from(15)];

        // Convert to slices (in a real scenario, these would be slices of existing trace data)
        let main_data: Vec<&[FE17]> = vec![&main_row0[..], &main_row1[..], &main_row2[..]];
        let aux_data: Vec<&[FE17]> = vec![&aux_row0[..], &aux_row1[..], &aux_row2[..]];

        // Test 1: new() - Create a TableView
        let table_view = TableView::new(main_data.clone(), aux_data.clone());

        // Verify the structure
        assert_eq!(table_view.data.len(), 3); // 3 rows
        assert_eq!(table_view.aux_data.len(), 3); // 3 rows

        // Test 2: get_main_evaluation_element() - Access main trace elements
        // Row 0, Column 0
        assert_eq!(
            table_view.get_main_evaluation_element(0, 0),
            &FE17::from(1)
        );
        // Row 0, Column 1
        assert_eq!(
            table_view.get_main_evaluation_element(0, 1),
            &FE17::from(2)
        );
        // Row 1, Column 0
        assert_eq!(
            table_view.get_main_evaluation_element(1, 0),
            &FE17::from(3)
        );
        // Row 2, Column 1
        assert_eq!(
            table_view.get_main_evaluation_element(2, 1),
            &FE17::from(6)
        );

        // Test 3: get_aux_evaluation_element() - Access auxiliary trace elements
        // Row 0, Column 0
        assert_eq!(
            table_view.get_aux_evaluation_element(0, 0),
            &FE17::from(10)
        );
        // Row 0, Column 1
        assert_eq!(
            table_view.get_aux_evaluation_element(0, 1),
            &FE17::from(11)
        );
        // Row 1, Column 0
        assert_eq!(
            table_view.get_aux_evaluation_element(1, 0),
            &FE17::from(12)
        );
        // Row 2, Column 1
        assert_eq!(
            table_view.get_aux_evaluation_element(2, 1),
            &FE17::from(15)
        );

        // Test 4: Verify data and aux_data fields are accessible
        assert_eq!(table_view.data[0].len(), 2); // First row has 2 columns
        assert_eq!(table_view.data[1][0], FE17::from(3)); // Direct access
        assert_eq!(table_view.aux_data[2][1], FE17::from(15)); // Direct aux access

        // Test 5: Create an empty TableView
        let empty_main: Vec<&[FE17]> = vec![];
        let empty_aux: Vec<&[FE17]> = vec![];
        let empty_view = TableView::new(empty_main, empty_aux);
        assert_eq!(empty_view.data.len(), 0);
        assert_eq!(empty_view.aux_data.len(), 0);

        // Test 6: Clone and equality
        let cloned_view = table_view.clone();
        assert_eq!(cloned_view, table_view);
    }
}
