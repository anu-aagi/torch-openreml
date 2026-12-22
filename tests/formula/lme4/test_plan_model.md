# Formula model test plan

Compare estimates, standard errors, variance components, log-likelihood,
predictions and named BLUPs with lme4 1.1-37 reference values. Use john_alpha
and the deterministic numeric slope example in conftest.py. Compare model-scale
parameters with tolerances for different optimisers. Exercise fixed-only,
random-only and nonconverged fits, dtype conversion and backend selection.
Export the result tables without row labels and check that coefficient names,
composite group identifiers and residual quantile labels survive in columns.
Verify that a deficient fixed design drops columns by default, that explicit
`rank_deficient="error"` stops fitting, and that invalid policies are rejected even
for full-rank and random-only models. Check retained coefficient names and counts
in rank-deficient fits.
