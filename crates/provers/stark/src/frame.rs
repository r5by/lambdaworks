use crate::{table::TableView, trace::LDETraceTable};
use itertools::Itertools;
use lambdaworks_math::field::traits::{IsField, IsSubFieldOf};

/// A frame represents a collection of trace steps.
/// The collected steps are all the necessary steps for
/// all transition constraints over a trace to be evaluated.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame<'t, F: IsSubFieldOf<E>, E: IsField>
where
    E: IsField,
    F: IsSubFieldOf<E>,
{
    steps: Vec<TableView<'t, F, E>>,
}

impl<'t, F: IsSubFieldOf<E>, E: IsField> Frame<'t, F, E> {
    pub fn new(steps: Vec<TableView<'t, F, E>>) -> Self {
        Self { steps }
    }

    pub fn get_evaluation_step(&self, step: usize) -> &TableView<'t, F, E> {
        &self.steps[step]
    }

    pub fn read_from_lde(
        lde_trace: &'t LDETraceTable<F, E>,
        row: usize,
        offsets: &[usize],
    ) -> Self {
        let blowup_factor = lde_trace.blowup_factor;
        let num_rows = lde_trace.num_rows();
        let step_size = lde_trace.lde_step_size;

        let lde_steps = offsets
            .iter()
            .map(|offset| {
                let initial_step_row = row + offset * step_size;
                let end_step_row = initial_step_row + step_size;
                let (table_view_main_data, table_view_aux_data) = (initial_step_row..end_step_row)
                    .step_by(blowup_factor)
                    .map(|step_row| {
                        let step_row_idx = step_row % num_rows;
                        let main_row = lde_trace.get_main_row(step_row_idx);
                        let aux_row = lde_trace.get_aux_row(step_row_idx);
                        (main_row, aux_row)
                    })
                    .unzip();

                TableView::new(table_view_main_data, table_view_aux_data)
            })
            .collect_vec();

        Frame::new(lde_steps)
    }

    pub fn read_step_from_lde(
        lde_trace: &'t LDETraceTable<F, E>,
        step: usize,
        offsets: &[usize],
    ) -> Self {
        let blowup_factor = lde_trace.blowup_factor;
        let num_rows = lde_trace.num_rows();
        let step_size = lde_trace.lde_step_size;
        let row = lde_trace.step_to_row(step);

        let lde_steps = offsets
            .iter()
            .map(|offset| {
                let initial_step_row = row + offset * step_size;
                let end_step_row = initial_step_row + step_size;
                let (table_view_main_data, table_view_aux_data) = (initial_step_row..end_step_row)
                    .step_by(blowup_factor)
                    .map(|step_row| {
                        let step_row_idx = step_row % num_rows;
                        let main_row = lde_trace.get_main_row(step_row_idx);
                        let aux_row = lde_trace.get_aux_row(step_row_idx);
                        (main_row, aux_row)
                    })
                    .unzip();

                TableView::new(table_view_main_data, table_view_aux_data)
            })
            .collect_vec();

        Frame::new(lde_steps)
    }
}

#[cfg(test)]
mod tests {
    //todo> understand frame.rs usage
    use super::*;
    use crate::trace::LDETraceTable;
    use lambdaworks_math::field::{element::FieldElement, fields::u64_prime_field::U64PrimeField};

    type FE17 = FieldElement<U64PrimeField<17>>;

    #[test]
    fn test_frame_creation_and_get_evaluation_step() {
        // Create simple TableView instances for testing
        let data1: Vec<&[FE17]> = vec![];
        let aux_data1: Vec<&[FE17]> = vec![];
        let view1 = TableView::new(data1, aux_data1);

        let data2: Vec<&[FE17]> = vec![];
        let aux_data2: Vec<&[FE17]> = vec![];
        let view2 = TableView::new(data2, aux_data2);

        // Create a Frame with two steps
        let steps = vec![view1.clone(), view2.clone()];
        let frame = Frame::new(steps);

        // Test that we can retrieve the correct steps
        assert_eq!(frame.get_evaluation_step(0), &view1);
        assert_eq!(frame.get_evaluation_step(1), &view2);
    }

    #[test]
    fn test_frame_read_from_lde() {
        // Create a simple LDE trace table with 8 rows, 2 columns
        // Column 0: [1, 3, 5, 7, 9, 11, 13, 15]
        // Column 1: [2, 4, 6, 8, 10, 12, 14, 16]
        let col0: Vec<FE17> = (1..=16).step_by(2).map(FE17::from).collect();
        let col1: Vec<FE17> = (2..=16).step_by(2).map(FE17::from).collect();
        let main_columns = vec![col0, col1];
        let aux_columns: Vec<Vec<FE17>> = vec![];

        let lde_trace = LDETraceTable::from_columns(
            main_columns,
            aux_columns,
            1,              // trace_step_size = 1
            2,              // blowup_factor = 2
        );

        // Read a frame from row_id=3 with offsets [1, 2]
        // This should read 2 steps at row_3(initial step row) + offsets*blow_factor
        // therefore, steps are {row_5, row_7}
        let offsets = vec![1, 2];
        let frame = Frame::read_from_lde(&lde_trace, 3, &offsets);

        // Verify we got 2 steps
        assert_eq!(frame.steps.len(), 2);

        // First step should read from row 5 (elements 11, 12)
        let step0 = frame.get_evaluation_step(0);
        assert_eq!(step0.data.len(), 1); // lde_step_size / blowup_factor = 2 / 2 = 1 row
        assert_eq!(step0.data[0][0], FE17::from(11));
        assert_eq!(step0.data[0][1], FE17::from(12));

        // Second step should read from row 7 (elements 15, 16)
        let step1 = frame.get_evaluation_step(1);
        assert_eq!(step1.data.len(), 1);
        assert_eq!(step1.data[0][0], FE17::from(15));
        assert_eq!(step1.data[0][1], FE17::from(16));
    }

    #[test]
    fn test_frame_read_step_from_lde() {
        // Create a simple LDE trace table with 16 rows, 3 columns
        // Create columns with simple incremental values for easy testing
        let col0: Vec<FE17> = (0..16).map(|i| FE17::from(i * 3)).collect();
        let col1: Vec<FE17> = (0..16).map(|i| FE17::from(i * 3 + 1)).collect();
        let col2: Vec<FE17> = (0..16).map(|i| FE17::from(i * 3 + 2)).collect();
        let main_columns = vec![col0, col1, col2];
        let aux_columns: Vec<Vec<FE17>> = vec![];

        let lde_trace = LDETraceTable::from_columns(
            main_columns,
            aux_columns,
            2,              // trace_step_size = 2
            2,              // blowup_factor = 2
        );

        // Read a frame for step 1 with offsets [0, 1, 2]
        // step 1 corresponds to row = 1 * lde_step_size = 1 * (2 * 2) = 4
        let offsets = vec![0, 1, 2];
        let frame = Frame::read_step_from_lde(&lde_trace, 1, &offsets);

        // Verify we got 3 evaluation steps (one for each offset)
        assert_eq!(frame.steps.len(), 3);

        // First evaluation step (offset 0) starts at row 4
        let step0 = frame.get_evaluation_step(0);
        assert_eq!(step0.data.len(), 2); // lde_step_size / blowup_factor = 4 / 2 = 2 rows per step
        // Row 4: columns are [12, 13, 14]
        assert_eq!(step0.data[0][0], FE17::from(12));
        assert_eq!(step0.data[0][1], FE17::from(13));
        assert_eq!(step0.data[0][2], FE17::from(14));

        // Second evaluation step (offset 1) starts at row 4 + 4 = 8
        let step1 = frame.get_evaluation_step(1);
        // Row 8: columns are [24, 25, 26]
        assert_eq!(step1.data[0][0], FE17::from(24));
        assert_eq!(step1.data[0][1], FE17::from(25));
        assert_eq!(step1.data[0][2], FE17::from(26));

        let step2 = frame.get_evaluation_step(2);
        assert_eq!(step2.data[1][2], FE17::from(10));
    }
}
