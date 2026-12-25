---
pretty_name: HIPPO Hip Implant Finite Element Benchmark
tags:
  - biomechanics
  - finite-element
  - tabular-regression
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.parquet
      - split: validation
        path: data/validation.parquet
      - split: test
        path: data/test.parquet
---

# HIPPO generative design training tables

This package provides **1,124 scenario rows for 281 stem designs across 93 CT-derived femur cases**. The labels describe simulated shielding, stem stress and bone–implant interface motion at 0.4 mm. Each stem design has four prescribed conditions, combining two loading directions with two interface stiffnesses.

| Split | Cases | Designs | Rows |
| --- | ---: | ---: | ---: |
| Train | 65 | 197 | 788 |
| Validation | 14 | 42 | 168 |
| Test | 14 | 42 | 168 |

The patient splits and numerical labels come from the frozen HIPPO v0.1.0 release. The Parquet export adds design family and two mesh sensitivity fields. Read [the column roles](task_columns.json) before selecting features. All designs for a patient share the same split. Model targets should vary and features should be available at prediction time.

Use these splits to train and evaluate a mechanical scorer for candidate designs. See the [training guide](../docs/ml-guide.md) for how to connect a scorer to a generative model. The public data supports tabular simulation benchmarking. It excludes images, meshes, dense fields, measured stem outcomes, and clinical labels. The upstream cohort covers women over 55. The reported outcomes apply to the prescribed mesh, load and interface conditions. Mesh sensitivity and the ongoing strict CUDA reruns are documented separately.

From the GitHub repository root, use:

~~~python
from datasets import load_dataset

hippo = load_dataset(
    "parquet",
    data_files={
        split: f"hf/data/{split}.parquet"
        for split in ("train", "validation", "test")
    },
)
~~~

Credit the frozen HIPPO v0.1.0 release and HFValid v3 by Aldieri, La Mattina, Szyszko, Baruffaldi, and Viceconti (2025), University of Bologna. The upstream HFValid imaging and masks use CC BY 4.0. [HIPPO release](https://github.com/KhanutBJ/hippo-fe-dataset/releases/tag/v0.1.0) | [HFValid v3](https://amsacta.unibo.it/id/eprint/8431/) | [HIPPO validation](https://github.com/KhanutBJ/hippo-fe-dataset/tree/main/validation)
