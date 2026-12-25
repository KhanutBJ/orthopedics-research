# HIPPO Generative Model Plan

HIPPO explores how a model could propose porous titanium hip stems from patient anatomy and estimate their mechanical response. The research goal is to help engineers choose which designs deserve independent simulation and physical testing.

![Graphical abstract showing anatomy, design geometry, mechanical guidance and candidate review](docs/hippo-figures/graphical-abstract.png)

The graphic combines illustrations from the HIPPO draft with a schematic of the proposed workflow. The dataset contains simulated mechanical outcomes. Model training and clinical validation remain future work.

## The design problem

A hip stem and the surrounding bone share the load. When a stiff stem carries more of it, nearby bone can experience less mechanical loading. This is called stress shielding. Changing the internal pore pattern can alter load transfer, but the stem also needs adequate strength and stability.

The proposed workflow would generate several candidates for a given anatomy, estimate shielding, stress and interface motion, and shortlist designs for further checks. Engineers could use the shortlist to prioritize detailed finite element (FE) simulations and printed prototypes.

![Anatomical CT views and segmented femur](docs/hippo-figures/anatomy.jpg)

*CT views and a femur mask from the HIPPO draft. Source anatomy is from HFValid v3.*

## Understanding the dataset

### What is available?

The full research archive contains 101 CT-derived proximal femur cases from HFValid v3, with aligned bone masks, fitted stem information, design masks and dense simulation fields. The common 2.0 mm FE grid contains 1,212 designs and 4,848 scenario rows. The patient split is 71 training, 15 validation and 15 test cases.

The public benchmark contains 281 designs across 93 cases at 0.4 mm FE resolution. There are 93 solid controls, 93 graded gyroid designs, 93 graded diamond designs and two selected freeform designs. Each design has four scenarios, giving 1,124 rows. The public split is 65 training, 14 validation and 14 test cases.

The public Parquet files contain numerical summaries and quality information. CT volumes, geometry masks and dense fields belong to the full research archive. The public tables support mechanical scoring and candidate ranking. Training a CT conditioned shape decoder requires the corresponding archive files.

| Public split | Cases | Designs | Scenario rows |
| --- | ---: | ---: | ---: |
| Train | 65 | 197 | 788 |
| Validation | 14 | 42 | 168 |
| Test | 14 | 42 | 168 |
| Total | 93 | 281 | 1,124 |

### How the designs differ

The solid stem provides a matched control. Gyroid and diamond are periodic lattice families whose material fraction can vary along the stem. Freeform designs can vary pore direction and density through space, including nonperiodic patterns.

![Examples of nonperiodic pore architectures](docs/hippo-figures/pore-designs.jpg)

*Examples from the HIPPO draft show how internal geometry can vary within a fitted stem envelope.*

The full archive includes 0.4 mm design masks paired with fields computed on a common 2.0 mm FE grid. Design mask spacing and FE solve spacing describe different grids. The public 0.4 mm benchmark provides separate summary results for its selected designs.

### What a row contains

One row represents a design, a femur case, a load direction and an interface condition. Axial and oblique loads each have a nominal magnitude of 1,800 N. Each direction is combined with compliant and stiff interface conditions.

| Field | Meaning |
| --- | --- |
| `shielding_pct` | Total simulated bone unloading in percent |
| `distal_pp`, `middle_pp`, `proximal_pp` | Regional contributions to total shielding in percentage points |
| `stem_vm_element_peak_p99_MPa` | 99th percentile of element peak von Mises stress |
| `fatigue_goodman_p99_30` | Goodman utilization using the 30% endurance assumption |
| `interface_tangential_p95_um` | Area weighted 95th percentile of tangential interface motion |
| `family`, `load`, `interface`, `stem_voxel_count` | Candidate inputs when known before solving |
| `patient_id`, `design_id`, `geometry_sha256` | Identifiers for grouping and provenance |

Regional maps can reveal differences that a total shielding value hides. The field atlas in the draft illustrates this idea on a legacy grid. Dense maps require the corresponding simulation arrays.

![Legacy FE field atlas showing local strain energy loss](docs/hippo-figures/field-atlas.jpg)

*Illustrative legacy 4 mm fields under axial loading and compliant contact. The color scale shows positive strain energy density loss.*

The [data dictionary](datasets/hippo/docs/data-dictionary.md) explains units and diagnostics. The [column roles](datasets/hippo/hf/task_columns.json) identify example predictors, targets and quality fields.

### Load the public tables

Install the Python package `datasets` and run this from the repository root.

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

The [dataset directory](datasets/hippo/README.md) contains the frozen CSVs, Parquet splits, provenance and validation reports.

## Proposed generative model

### Encode anatomy and geometry

A pretrained CT encoder such as CT-FM could extract spatial features from the femur crop. A trainable adapter would align those features with the design representation. A conditional variational autoencoder could encode a stem mask into a spatial latent code and reconstruct it using a signed distance decoder.

The signed distance field describes the surface of the stem and its pores. Its zero surface can be converted to a mesh for independent inspection. This requires geometry files from the full archive.

### Learn mechanical guidance

A proposed graph model would connect local anatomy and design features. Its prediction heads could estimate regional unloading and screen stress and motion. Training against FE fields would encourage the design code to retain information relevant to mechanics.

![Proposed HIPPO architecture](docs/hippo-figures/architecture.jpg)

*Architecture from the draft. The CT encoder, design encoder, graph scorer and decoder are proposed components.*

A simple first experiment can train a tabular scorer on the public data. Use features available before solving and predict `shielding_pct`. Compare against a training set median and evaluate on held out patients. Add separate stress and motion targets once the baseline is established.

### Train and sample candidates

The draft proposes warming up the geometry decoder with signed distance reconstruction, then jointly training geometry and mechanical prediction. Its starting settings include an 8 by 8 by 8 latent grid with 32 channels, AdamW at 0.0003, up to 50 geometry epochs and up to 100 joint epochs, with three seeds. These settings remain untested.

The joint objective would combine geometry reconstruction, latent regularization, dense FE prediction and mechanical constraint errors. A regional activity loss could use Huber error between predicted and simulated unloading.

At inference, encode known designs or sample nearby latent codes. Score small variations, reject candidates predicted to exceed fatigue or motion limits, and decode a diverse shortlist. Recheck finalists with FE. Set prediction margins using validation patients.

![Proposed candidate selection workflow](docs/hippo-figures/candidate-selection.jpg)

*The draft illustrates scoring latent candidates before decoding the selected shapes.*

## Evaluation plan

Keep every design and scenario from a patient in the same split. Tune using validation patients and reserve test patients for the final comparison. A separate recipe holdout can test transfer to unseen design combinations.

Compare against solid stems, graded gyroid and diamond, direct ranking of a fixed library, and procedural freeform designs. Model comparisons can include an unguided VAE, a property guided VAE, a latent search method and a graph surrogate. The draft also identifies pVAE-CNN, PC-VAE with PPO, MeshGraphNets and robust Voronoi optimization as methods to investigate.

Match anatomy, loading, interface assumptions, candidate budgets and independent FE verification across methods. Published results from different tasks cannot establish a head to head advantage.

Report prediction error by endpoint and patient. For design selection, report FE verified hit at three, feasible coverage, regret, design diversity, runtime and FE calls. Keep predicted and independently verified outcomes separate. A discovery claim requires a new geometry to improve the verified tradeoff against strong controls on held out anatomy.

![Proposed evaluation measures](docs/hippo-figures/evaluation.jpg)

*The draft groups evaluation into verified design success, prediction accuracy and computational cost.*

## Evidence and limitations

The source cohort contains women over 55 from one institution. Generalization to other populations and sites remains untested. Two public outcome columns are constant, so they provide no useful variation for supervised prediction.

The original frozen release passed its equilibrium checks. A tighter CUDA follow-up is tracked in the [validation report](datasets/hippo/validation/README.md). Comparing 2.0 mm and 0.4 mm changed the minimum-shielding design for 10 of 93 cases. Independent full-size 0.2 mm solutions remain open.

Instrumented hip loads can help assess loading assumptions. Published lattice compression tests can inform material checks. These studies do not provide matched outcomes for the HIPPO stems. The [external validation review](datasets/hippo/validation/EXTERNAL_VALIDATION_DATASETS.md) describes the available evidence.

## Path to physical testing

First establish numerical stability and compare methods on held out anatomy. Next, check printed geometry and mechanical behavior in matched bench experiments. A blinded study with an implant R&D team and an independent lab could then compare engineering time, FE calls and the number of candidates that meet the same criteria.

The proposed first use is preclinical design screening. Clinical outcome prediction and implant safety require further evidence.

## Sources and further reading

- [HFValid v3](https://amsacta.unibo.it/id/eprint/8431/) supplies the source anatomy and masks.
- [HIPPO dataset card](datasets/hippo/docs/dataset-card.md) describes the public benchmark and its scope.
- [Training and evaluation guide](datasets/hippo/docs/ml-guide.md) explains feature selection and patient splits.
- [HIPPO validation report](datasets/hippo/validation/README.md) tracks numerical checks and mesh sensitivity.
- Illustrations are adapted from the HIPPO research draft by Khanut Boonjong. The draft discusses CT-FM, property guided autoencoders, energy informed graph transformers, MeshGraphNets and GRAPE-LM as research directions.

## Other research

The previous pelvic completion project is documented in the [archive](archive/pelvic-completion/README.md).
