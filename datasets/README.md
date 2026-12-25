# Datasets

[HIPPO](hippo/README.md) is a numerical benchmark for comparing simulated femoral stem behavior. It contains 281 designs, 93 cases, and 1,124 rows. Start with the [Hugging Face-compatible Parquet splits](hippo/hf/README.md), [data dictionary](hippo/docs/data-dictionary.md), or [validation report](hippo/validation/README.md).

To load the dataset from this repository's root:

~~~python
from datasets import load_dataset

splits = ("train", "validation", "test")
hippo = load_dataset(
    "parquet",
    data_files={split: f"datasets/hippo/hf/data/{split}.parquet" for split in splits},
)
~~~

## Upstream updates

The [dedicated HIPPO repository](https://github.com/KhanutBJ/hippo-fe-dataset) receives the verified solver updates. This repository includes a Git subtree snapshot, with its upstream commit recorded in the subtree merge history. A maintainer can update the snapshot with:

~~~bash
git subtree pull --prefix=datasets/hippo https://github.com/KhanutBJ/hippo-fe-dataset.git main --squash
(cd datasets/hippo && shasum -a 256 -c SHA256SUMS.txt)
~~~
