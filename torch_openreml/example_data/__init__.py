"""Example datasets with identifiers in ordinary pandas DataFrame columns.

The library ignores the DataFrame index. Use columns such as ``plot`` in
``john_alpha`` and ``genotype`` in ``fa_met`` to identify plots and genotypes.
"""

from torch_openreml.example_data.read_example_data import (
    fa_met,
    fa_met_params,
    john_alpha,
    load_wheat_marker_100,
)
