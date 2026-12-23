# Formula prediction test plan

Compare training predictions to the matrix backend. Check partial predictions
against individual BLUP contributions for correlated and split random terms.
Exercise reordered categories, repeated row labels, missing columns, new group
levels, fixed-only selection and invalid random-effect specifications.
Verify that predictions, fitted values and residuals return one value column
and follow ``design.row_positions`` when training labels are non-unique and
some observations are omitted.
Compare fits, summaries, group combinations and predictions under duplicate
hierarchical row labels that share names with model variables. Reject a missing
variable even when the input supplies a row label with that name.
Compare predictions after dropping a redundant column with
those from an explicitly reduced formula, including data without that column.
