# HIPPO

HIPPO is a dataset for developing and evaluating models that propose porous titanium hip stems. It connects stem design choices with simulated bone shielding, stem stress and motion at the bone implant interface.

The public release contains **281 designs across 93 femur cases**. Each design has four simulation rows, giving **1,124 rows** in total. The data can help a model learn which design choices are associated with lower shielding and how those choices affect other mechanical measures.

## Using HIPPO for generative design

A practical starting point is to generate or select candidate design parameters, then use the simulation labels to train a model that scores each candidate. Compare candidates under the same loading and interface conditions. Screen shielding, stress and interface motion together, and verify promising designs with an independent finite element solve.

| Task | Inputs | Training target |
| --- | --- | --- |
| Mechanical surrogate | Design family, material voxel count, load and interface | Simulated shielding, stress or motion |
| Candidate ranking | Designs for the same case and condition | Relative simulated performance |
| Conditional generation | Geometry and anatomy from the full research archive | Stem geometry and its paired simulation fields |

The public Parquet files contain summary tables. They support the first two tasks directly. Training a model to decode new 3D shapes from CT requires the corresponding CT volumes, geometry masks and simulation fields from the full research archive. The public files contain no clinical outcome labels.

## Dataset access

[Load the Parquet splits](#quickstart) | [Read the dataset card](docs/dataset-card.md) | [Read the data dictionary](docs/data-dictionary.md) | [Review validation evidence](validation/README.md)

The full archive covers 101 CT-derived femur cases. The public 0.4 mm benchmark covers 93 of them. Keep all designs from a patient in the same split when training or evaluating a model.

## Quickstart

~~~bash
git clone https://github.com/KhanutBJ/hippo-fe-dataset.git
cd hippo-fe-dataset
python -m pip install datasets
~~~

~~~python
from datasets import load_dataset

splits = ("train", "validation", "test")
hippo = load_dataset(
    "parquet",
    data_files={split: f"hf/data/{split}.parquet" for split in splits},
)

inputs = ["family", "load", "interface", "stem_voxel_count"]
target = "shielding_pct"
print(hippo["train"].select_columns(inputs + [target])[0])
~~~

| Split | Cases | Designs | Scenario rows |
| --- | ---: | ---: | ---: |
| Train | 65 | 197 | 788 |
| Validation | 14 | 42 | 168 |
| Test | 14 | 42 | 168 |
| **Total** | **93** | **281** | **1,124** |

All designs and scenarios for a case stay in one split. Preserve these groups when tuning or resampling. The four conditions combine axial or oblique **1,800 N** loading with compliant or stiff interfaces. The release includes 93 solid, 93 graded gyroid, 93 graded diamond, and two freeform designs.

[Frozen CSV release](https://github.com/KhanutBJ/hippo-fe-dataset/releases/tag/v0.1.0) | [Generative design guide](docs/ml-guide.md)

## Repository map

| Path | What to open |
| --- | --- |
| [`hf/`](hf/README.md) | Hugging Face dataset card, split Parquet files, and [column roles for ML](hf/task_columns.json) |
| [`docs/`](docs/README.md) | Dataset construction, data dictionary, and evaluation guide |
| [`whole_pore/0.4mm/`](whole_pore/0.4mm) | Frozen per-design CSVs, for example [Pat001 solid](whole_pore/0.4mm/Pat001/solid.csv) |
| [`design_manifest.csv`](design_manifest.csv) | [`patient_splits_0p4mm.json`](patient_splits_0p4mm.json) | Design keys, source hashes, and patient assignments |
| [`quality_flags.csv`](quality_flags.csv) | [`independent_audit.json`](independent_audit.json) | Frozen quality flags and independent verification counts |
| [`validation/`](validation/README.md) | Ongoing strict CUDA reruns, mesh evidence, and external benchmark comparisons |
| [`scripts/export_hf.py`](scripts/export_hf.py) | [`SHA256SUMS.txt`](SHA256SUMS.txt) | Rebuild the ML view and verify repository files |

The Parquet files reshape **v0.1.0** and its split metadata. The [strict CUDA follow-up](validation/README.md) publishes reruns separately. This lets experiments cite stable labels while newer verification evidence arrives.

## Read before using

- All 281 frozen designs passed the original equilibrium checks. A tighter CUDA residual gate is tracked in the live [validation report](validation/README.md).
- Mesh resolution matters. Comparing 2 mm and 0.4 mm changed the minimum-shielding design for 10 of 93 cases. Independent full-case 0.2 mm solutions are still pending. [Audit](independent_audit.json)
- The input cohort consists of women over 55 from HFValid, and the simulated domain is the proximal femur crop. The results depend on that cohort, prescribed loads, interface conditions, and the material model. [Dataset card](docs/dataset-card.md)
- For supervised learning, keep patient identifiers, solver diagnostics, outcome-derived flags, and other simulated outcome columns out of the feature set. Two outcome fields are constant. [Evaluation guide](docs/ml-guide.md)

## Attribution

Cite the [HIPPO release](https://github.com/KhanutBJ/hippo-fe-dataset/releases/tag/v0.1.0) and the upstream **HFValid v3** dataset by Aldieri, La Mattina, Szyszko, Baruffaldi, and Viceconti (2025), University of Bologna. HIPPO uses derived proximal crops, generated stem designs, and simulated mechanical outcomes. The upstream imaging and masks are available under CC BY 4.0 at their source. [HFValid v3 and source license](https://amsacta.unibo.it/id/eprint/8431/)
