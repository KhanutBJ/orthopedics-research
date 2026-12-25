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

## Machine learning tasks

The first experiment can use the public tables to learn a mechanical scorer. The longer term goal is a model that proposes a new 3D stem for a given anatomy and predicts how it will behave.

![Three ML tasks showing inputs, outputs, checks and data requirements](docs/hippo-figures/ml-tasks.png)

*The first two tasks use the public summary tables. Learning to generate shapes requires the CT and geometry files in the full archive.*

### Task 1: Predict mechanical outcomes

**Input.** Start with `family`, `stem_voxel_count`, `load` and `interface` when these values are available for a proposed design.

**Target.** Predict `shielding_pct`. Train separate targets for stem stress and interface motion as the next experiment. The regional fields `distal_pp`, `middle_pp` and `proximal_pp` describe where shielding occurs.

**Evaluation.** Compare mean absolute error with a training-set median baseline. Report error by patient, family and loading condition. Fit preprocessing on training patients and select settings using validation patients.

The public features describe broad design properties. They may give identical inputs for two different shapes. Predicting differences between such shapes requires additional geometry features.

### Task 2: Rank designs for one anatomy

**Input.** Group designs from the same patient and compare them under the same load and interface condition. Use the predicted outcomes from Task 1.

**Target.** Rank candidates by shielding while applying predefined stress and motion limits. A ranking label can be derived from the FE outcomes for the matched designs.

**Evaluation.** Measure rank agreement and the fraction of cases where the best feasible design appears in the top three. Report regret as the gap between the selected design and the best feasible reference. Record cases with no feasible candidate.

Compare against a fixed library of solid, graded gyroid and graded diamond controls. Use the same conditions and screening limits for every method.

### Task 3: Generate a stem from anatomy

**Input.** Use the CT crop, bone mask and fitted stem envelope. During training, pair these with the stem geometry and its simulated mechanical fields from the full archive.

**Target.** Reconstruct the stem shape and predict regional or dense mechanical outcomes. A conditional variational autoencoder could learn a spatial shape code. A signed distance decoder could turn that code into a surface for mesh export.

**Evaluation.** Check reconstruction quality, geometry validity and mechanical prediction on held out patients. For generated candidates, run independent FE simulations and report the verified tradeoff between shielding, stress and motion.

The public tables alone cannot train the shape decoder. A geometry hash identifies a design and cannot reconstruct its surface.

## Proposed model workflow

![Training and candidate review steps for the proposed HIPPO model](docs/hippo-figures/model-workflow.png)

*The top row uses known designs and simulated labels for training. The bottom row shows how a trained model could propose and screen candidates for a new CT.*

A pretrained CT encoder such as CT-FM could extract spatial features from the femur crop. A trainable adapter would connect these features to the design representation. A graph model could combine local anatomy, design features and loading inputs to predict regional unloading and mechanical screens.

The draft proposes warming up the shape decoder with signed distance reconstruction, then training geometry and mechanical prediction jointly. Its starting settings include an 8 by 8 by 8 latent grid with 32 channels, AdamW at 0.0003, up to 50 geometry epochs and up to 100 joint epochs, with three seeds. These settings remain untested.

The joint objective could combine shape reconstruction, latent regularization, dense FE prediction and stress or motion errors. A regional Huber loss could compare predicted and simulated unloading.

At inference, sample variations of the shape code, score them and screen candidates against the mechanical limits. Decode a diverse shortlist and verify it with independent FE. Estimate prediction margins using validation patients.

## Evaluation plan

Keep every design and scenario from one patient in the same split. Reserve test patients for the final comparison. A separate recipe holdout can test transfer to unseen design combinations.

Compare the proposed model against direct ranking of a fixed library and procedural freeform designs. Model comparisons can include an unguided VAE, a property guided VAE, latent search and a graph surrogate. The draft also identifies pVAE-CNN, PC-VAE with PPO, MeshGraphNets and robust Voronoi optimization as methods to investigate.

Match anatomy, loading, interface assumptions, candidate budgets and FE verification across methods. Report prediction error by endpoint and patient. For generated designs, report verified hit at three, feasible coverage, regret, geometry diversity, runtime and FE calls. Report predicted and independently verified outcomes separately.

A discovery claim requires a new geometry to improve the verified tradeoff against strong controls on held out anatomy.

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
