# HIPPO dataset card

HIPPO supports research on generative design of porous titanium hip stems. Use the public tables to learn a mechanical scoring function or compare candidates for the same anatomy. A shape generator conditioned on CT also needs the geometry and field files from the full research archive. See the [training guide](ml-guide.md) for the available inputs and targets.

## Source cohort and simulation

The public HIPPO release contains numerical summaries from 93 of the 101 HFValid v3 cases in the full HIPPO research archive. The source cohort consists of women over 55 whose clinical CT scans were collected for planning contralateral hip arthroplasty. HIPPO uses a proximal femur crop. The legacy directory name `whole_pore` and the `simulation_scope` value refer to that computational domain. [HFValid v3](https://amsacta.unibo.it/id/eprint/8431/) | [Domain audit](../independent_audit.json)

For each anatomy, the benchmark includes solid, graded gyroid and graded diamond stem designs. Two cases have an additional freeform design. Each design has a result for every combination of axial or oblique 1,800 N loading and a compliant or stiff interface. The 0.4 mm calculations use a fixed HU-to-bone-modulus mapping. [Design manifest](../design_manifest.csv)

## Research archive and public benchmark

| Scope | Femur cases | Designs | Simulation conditions | Patient splits (train / validation / test) |
| --- | ---: | ---: | ---: | --- |
| Full research archive, common 2.0 mm FE grid | 101 | 1,212 | 4,848 | 71 / 15 / 15 |
| Public v0.1.0 benchmark, 0.4 mm FE grid | 93 | 281 | 1,124 | 65 / 14 / 14 |

The full research archive stores processed proximal-femur CT volumes in Hounsfield units and aligned segmentation masks in NIfTI format for all 101 cases. Each case has a solid stem, two graded TPMS controls and nine freeform candidates in the common 2.0 mm benchmark. The archive links 0.4 mm design masks to simulation fields computed on the 2.0 mm FE grid. Design-mask pitch and FE solve pitch describe different grids.

The public benchmark retains 93 sets of the three standard controls and two selected freeform designs. It contains one summary row for each of four load/interface conditions per design. The 1,124 rows share 93 anatomies, so patient-level splits are required for held-out evaluation.

## What the public files contain

The public package contains per-design and per-scenario summary tables, patient split identifiers, geometry digests, quality flags and validation reports. It excludes CT volumes, masks, dense displacement and stress fields, stem meshes, patient records and measured stem outcomes. A geometry digest identifies a simulated input. Reproducing a new solve or training a geometry-to-field model requires geometry and field data beyond these public tables.

The raw release is version 0.1.0. The Parquet files preserve its labels and add `family` from the manifest and two mesh flags from the quality table. Follow-up CUDA runs are published in a separate tree so a training dataset can cite a stable version. [Frozen release](https://github.com/KhanutBJ/hippo-fe-dataset/releases/tag/v0.1.0) | [Validation reports](../validation/README.md)

## Evidence and generalization

The frozen results passed the original equilibrium criteria: residuals at most `1e-6`, force balance at most `0.03 N`, and intact work error at most `0.01 N mm`. The stricter follow-up checks implant and intact residuals against `1.5e-9`. In the frozen data, 253 rows from 123 designs are above that tighter threshold. Track their separate reruns in the validation report. [Quality table](../quality_flags.csv) | [Follow-up status](../validation/README.md)

The 2 mm to 0.4 mm audit found 10 of 93 cases changed their minimum-shielding design, and 83 of 192 comparable design pairs reversed shielding order. Mesh-independent rankings are unverified. The current 0.2 mm work supplies a geometry and memory preflight. The independent full-case solve remains open. [Cross-check](../table_crosscheck.json) | [Mesh follow-up](../validation/Pat033_0p2_geometry_preflight_verified.json)

Instrumented hip loads inform the loading assumptions, and the Hossain and Ghafoor data inform coupon tests. The external measurements come from separate studies and provide no patient-matched labels for the generated HIPPO stems. Claims about clinical outcomes, device safety, and clinical treatment decisions need their own evidence. [External benchmarks](../validation/EXTERNAL_VALIDATION_DATASETS.md)
