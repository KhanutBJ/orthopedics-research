# Data dictionary

Each outcome row describes one `(patient_id, design_id, mesh_mm, load, interface)` combination. The design manifest and quality table join on `(patient_id, design_id)`. The split joins on `patient_id`. The Parquet export adds design family and mesh flags to the frozen per-design CSVs.

| Fields | Type or unit | Meaning |
| --- | --- | --- |
| `patient_id`, `design_id` | string | Pseudonymous case key and stem design key. Group by `patient_id` for evaluation. |
| `split` | category | One of `train`, `validation`, `test`. |
| `load`, `interface` | category | Axial or oblique 1,800 N, crossed with compliant or stiff interface. |
| `mesh_mm`, `simulation_scope` | mm, category | Fixed 0.4 mm pitch and proximal crop calculation scope. |
| `geometry_sha256` | hexadecimal string | Input identity for reproducibility. |
| `shielding_pct`, `distal_pp`, `middle_pp`, `proximal_pp` | %, percentage points | Total simulated shielding with three regional contributions that sum to the total. |
| `stem_vm_mean_tensor_p95_MPa`, `stem_vm_element_peak_p99_MPa` | MPa | Percentile summaries of simulated stem von Mises stress, using different element stress definitions. |
| `fatigue_goodman_p99_20`, `fatigue_goodman_p99_30`, `fatigue_goodman_p99_40` | dimensionless | Simulated 99th percentile Goodman usage for three endurance assumptions. |
| `interface_tangential_p95_um` | µm | Area-weighted 95th percentile of simulated tangential interface motion. |
| `area_fraction_motion_over_150` | fraction | Interface area fraction above 150 µm. Constant at zero. |
| `contact_area_mm2`, `stem_voxel_count` | mm², integer | Interface area and material voxel count. Use as predictors only when the same quantity is available before solving for a new design. |
| `connected_fraction` | fraction | Retained connected fraction. Constant at one. |
| `elastic_residual`, `intact_elastic_residual` | dimensionless | Implant and intact-bone equilibrium residuals. |
| `force_balance_N`, `intact_force_balance_N`, `intact_work_error_Nmm` | N, N, N·mm | Solver verification diagnostics. |
| `family` | category | Design family from the manifest, added in Parquet. |
| `sensitive_endpoints_2_to_0p4mm` | string | Flagged endpoints from the frozen mesh comparison. Added in Parquet. |
| `patient_shielding_winner_changed_2_to_0p4mm` | boolean | Whether the minimum-shielding design changed for this patient in the mesh comparison. Added in Parquet. |

Use [the numeric profile](../metric_profile.csv) to inspect ranges and constant fields, and [the quality table](../quality_flags.csv) for threshold provenance.
