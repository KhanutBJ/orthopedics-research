# Training a model with HIPPO

HIPPO pairs stem designs with simulated mechanical outcomes. The public tables are useful for training a scoring model that can help select candidates for further simulation.

## Start with a mechanical surrogate

1. Load the fixed patient splits from [the Parquet files](../hf/README.md).
2. Choose a target such as `shielding_pct`. Start with `family`, `load`, `interface` and `stem_voxel_count` as inputs when those values are available for a new candidate.
3. Fit preprocessing and the model on training patients. Tune on validation patients and evaluate on test patients.
4. Compare against a training-set median baseline. Report errors by patient and design family, and check rankings within the same patient and condition.

Keep patient IDs, hashes, solver diagnostics, other outcomes and mesh flags out of the model inputs. The flags can help identify where evaluation errors are concentrated.

## Connect the scorer to a generator

A generator can propose candidate parameters or 3D geometries. A scorer can estimate their mechanical properties and help shortlist candidates under the same load and interface conditions. Check shortlisted designs with an independent finite element solve before making performance claims.

The public tables lack CT volumes and dense geometry or field arrays. A CT conditioned shape decoder needs the corresponding files from the full research archive. The archive contains 2.0 mm simulation fields paired with 0.4 mm design masks. A geometry digest in the public tables identifies a design and cannot reconstruct its shape.

## Evaluate on held out anatomy

Keep all designs and scenarios for a patient together. Test recipe or family generalization with a separately defined holdout. Report shielding, stress and motion separately. The [validation report](../validation/README.md) describes mesh sensitivity and strict CUDA evidence. Physical and clinical validation require matched measurements.

## Rebuild and verify

Run from the repository root.

~~~bash
python -m pip install pyarrow
python scripts/export_hf.py --output /tmp/hippo-parquet
shasum -a 256 -c SHA256SUMS.txt
~~~

The exporter checks source CSV digests, requires four scenarios per design and verifies patient splits. It reads each Parquet file back before publishing it locally.
