# HIPPO Generative Model Plan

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

## Proposed model plan

1. **Encode anatomy and design.** Use CT crops and stem geometry from the full research archive to learn representations of bone and porous structures.
2. **Predict mechanics.** Train a scorer on simulated shielding, stem stress and interface motion. The public tables provide a starting point for this step.
3. **Generate candidates.** Condition a shape decoder on the anatomy and desired mechanical properties. Propose several stem designs for each case.
4. **Evaluate candidates.** Rank designs under matched loads and interface conditions. Check shortlisted designs with independent finite element simulations.

Keep all designs from each patient in the same split. Evaluate on held out patients and report shielding, stress and motion separately. The model plan remains proposed. Training has not started.

The public tables support scoring and ranking. CT conditioned shape generation requires the corresponding CT and geometry files from the full research archive. The outcomes are simulated and have no matched clinical labels.

## Other research

The previous pelvic completion project is documented in the [archive](archive/pelvic-completion/README.md).
