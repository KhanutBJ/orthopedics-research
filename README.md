# HIPPO

HIPPO is a research dataset for training and evaluating models that propose porous titanium hip stems. It pairs stem designs with simulated mechanical outcomes so a model can learn to score candidates before further finite element testing.

## What is in the dataset?

The public benchmark contains **281 stem designs from 93 CT-derived femur cases**, with **1,124 simulation rows**. Each design is evaluated under two loading directions and two interface stiffness conditions.

The tables include simulated bone shielding, stem stress, fatigue utilization and interface motion. The full research archive also contains CT crops, segmentation masks, design geometry and dense simulation fields. Those files are needed to train a CT conditioned shape decoder.

## Start here

- [HIPPO dataset overview](datasets/hippo/README.md)
- [Training and evaluation guide](datasets/hippo/docs/ml-guide.md)
- [Hugging Face compatible Parquet splits](datasets/hippo/hf/README.md)
- [Data dictionary](datasets/hippo/docs/data-dictionary.md)
- [Validation and limitations](datasets/hippo/validation/README.md)

## Load the dataset

Run from the repository root after installing the `datasets` Python package.

~~~python
from datasets import load_dataset

hippo = load_dataset(
    "parquet",
    data_files={
        split: f"datasets/hippo/hf/data/{split}.parquet"
        for split in ("train", "validation", "test")
    },
)
print(hippo["train"][0])
~~~

## Generative design workflow

Train a mechanical scorer on design features and simulation targets such as shielding. Use the scorer to rank proposed designs under matched conditions. Verify shortlisted designs with an independent finite element solve. Keep all designs from each patient in the same split.

The public tables support scoring and ranking. Training a model to generate 3D shapes from CT requires the corresponding geometry and CT files from the full research archive. The outcomes are simulated and have no matched clinical labels.

## Other research

[Pelvic Bone Completion: Shape and Density from CT](PELVIC_README.md) contains the separate pelvic completion project, code and evaluation results.
