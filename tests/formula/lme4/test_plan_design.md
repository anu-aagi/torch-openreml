# Formula design test plan

Check treatment contrasts, first-factor indicators, column order, rank handling
and term slices using hand-built matrices. Verify the correspondence between
coefficient-major designs and covariance blocks. Check observed group combinations,
shared complete-case selection and errors for missing variables or unsupported factors.
Check retained and omitted zero-based positions independently of pandas row labels.
Check that dependent fixed columns are dropped by default with a warning and that
`rank_deficient="error"` raises. Verify that `rank_deficient="drop"` keeps the first
independent columns. Cover an intercept with all cell indicators and an interaction
that becomes unestimable after incomplete rows are omitted.
