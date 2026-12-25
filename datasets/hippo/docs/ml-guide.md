# ML evaluation guide

The public data supports tabular regression and within-anatomy comparison of simulated outcomes. Start with the fixed [train, validation, and test Parquet splits](../hf/README.md), and keep all rows from each patient together during resampling.

1. Select a single variable outcome such as `shielding_pct`. Fit preprocessing and any estimator on the training patients, tune on validation patients, and evaluate once on test patients.
2. Start with features available at inference time. `family`, `load`, `interface`, and `stem_voxel_count` are a simple baseline feature set when candidate voxel counts are known. Keep identifiers, hashes, residuals, other FE outcomes and quality flags out of features. Mesh flags are useful when auditing errors. [Machine-readable column roles](../hf/task_columns.json)
3. Compare against a training-set median baseline. Report mean error per patient, error by design family and scenario, and error on mesh-sensitive cases. Calculate rankings within each patient for the same load and interface.
4. For a surrogate of the frozen 0.4 mm labels, cite v0.1.0 and the Git commit used to obtain the Parquet files. Record any deliberate substitution of stricter rerun labels as a separate dataset version.

The two constant outcome fields, `connected_fraction` and `area_fraction_motion_over_150`, cannot support a meaningful supervised target for this release. The README example loads and inspects data.

## Rebuild and verify

Run these commands from the repository root. Use a separate output directory when checking or experimenting with the export.

~~~bash
python -m pip install pyarrow
python scripts/export_hf.py --output /tmp/hippo-parquet
shasum -a 256 -c SHA256SUMS.txt
~~~

The exporter checks each source CSV digest against the design manifest, requires all four scenarios per design, checks the frozen patient split, and reads each Parquet file back before it publishes the file locally.
