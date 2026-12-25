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

## Understanding the dataset

HIPPO starts with a practical design question. If a titanium stem carries much of the load, how does the surrounding bone respond? Changing the pores can change load transfer, stem stress and motion at the interface. A useful design needs to be evaluated across all three measures.

### Two levels of data

The full research archive contains 101 CT-derived proximal femur cases from HFValid v3. It includes CT crops, aligned bone masks, fitted stem information, design masks and dense simulation fields. The common 2.0 mm finite element grid contains 1,212 designs and 4,848 scenario rows. The patient split is 71 training, 15 validation and 15 test cases.

The public benchmark contains 281 designs across 93 of those cases. It includes 93 solid controls, 93 graded gyroid designs, 93 graded diamond designs and two selected freeform designs. Each design has four rows, giving 1,124 rows. The public split contains 65 training, 14 validation and 14 test cases. All designs from one patient stay in the same split.

The public 0.4 mm tables contain numerical summaries, design identifiers and quality information. They do not contain CT volumes, 3D meshes or dense fields. Access to the full archive is needed for a CT conditioned shape decoder. The public files can train a mechanical scorer and support comparisons between candidates.

### What one row means

A row describes one design in one anatomy under one loading direction and one interface stiffness. The four conditions combine axial or oblique 1,800 N loads with compliant or stiff interfaces. Compare designs within the same anatomy and condition.

The main targets include total shielding in percent, distal, middle and proximal contributions in percentage points, stem von Mises stress in MPa, Goodman fatigue utilization and the 95th percentile of tangential interface motion in micrometers. Fatigue utilization uses assumed endurance properties. The motion and stress values come from simulations.

For a first scorer, use `family`, `load`, `interface` and `stem_voxel_count` when those features are available for the proposed design. Predict `shielding_pct` as a first target. Keep patient IDs, geometry hashes, solver residuals and other outcome columns out of the input features. See the [column roles](datasets/hippo/hf/task_columns.json) and [data dictionary](datasets/hippo/docs/data-dictionary.md).

### How to use the data for generation

A generator can propose a stem shape or pore pattern. A mechanical scorer can estimate its response under each condition. Rank candidates using shielding, stress and motion, then run independent finite element checks on the shortlist. For shape generation, use the full archive to pair anatomy and design geometry with the corresponding simulation fields.

Begin with a training-set median baseline and a simple tabular scorer. Evaluate on held out patients, report error by family and condition, and measure whether the scorer ranks candidates correctly within each case. Recipe holdouts require a separate split. Keep the test patients out of model selection.

### What the evidence supports

The cohort comes from one source population of women over 55. The original equilibrium checks passed for the frozen release. A tighter CUDA follow-up is tracked in the [validation report](datasets/hippo/validation/README.md). Mesh refinement changed the minimum-shielding design in 10 of 93 cases in the comparison from 2.0 mm to 0.4 mm. Independent full-size 0.2 mm solutions remain an open validation task.

Published instrumented hip loads and printed lattice tests can inform separate checks of loading and material assumptions. They do not provide matched measurements for these generated stems. Clinical outcomes and implant safety require additional evidence. The [external validation review](datasets/hippo/validation/EXTERNAL_VALIDATION_DATASETS.md) explains the available comparisons.

## Proposed model plan

1. **Encode anatomy and design.** Use CT crops and stem geometry from the full research archive to learn representations of bone and porous structures.
2. **Predict mechanics.** Train a scorer on simulated shielding, stem stress and interface motion. The public tables provide a starting point for this step.
3. **Generate candidates.** Condition a shape decoder on the anatomy and desired mechanical properties. Propose several stem designs for each case.
4. **Evaluate candidates.** Rank designs under matched loads and interface conditions. Check shortlisted designs with independent finite element simulations.

Keep all designs from each patient in the same split. Evaluate on held out patients and report shielding, stress and motion separately. The model plan remains proposed. Training has not started.

The public tables support scoring and ranking. CT conditioned shape generation requires the corresponding CT and geometry files from the full research archive. The outcomes are simulated and have no matched clinical labels.

## Original HIPPO proposal and figures

The following pages reproduce the supplied research draft in order. Figures retain their original labels and attribution. The accompanying text makes the slide content searchable. The proposal describes intended model training and comparisons. Its older dataset counts and illustrative case values should be read alongside the verified figures above. The PDF does not include the speaker notes referenced on the sources slide.

### Draft page 1

![HIPPO draft page 1 with original figures](docs/hippo-draft-figures/slide-01.jpg)

<details>
<summary>Searchable slide text</summary>

I provide this as draft for our work

- I have generated a datasets of 101 patients

from simulations

- For goal: AI learn from patient’s CT → AI design

“porous” titanium implant with predicted mechanical properties

- These pages are only generated DRAFT from

my idea; subject to change with discussion!

</details>

### Draft page 2

![HIPPO draft page 2 with original figures](docs/hippo-draft-figures/slide-02.jpg)

<details>
<summary>Searchable slide text</summary>

Please read more on (Basics for our work):

Titanium design - Periodic (e.g. gyroid) vs non-periodic lattices - Stochastic design - Stress shielding, bone unloading, fatigue strength - Finite element method; Stress-strain mapping

AI - What is VAE? How generative AI? - CT-FM (Foundational model for CT imaging); this model reads images - Property-guided Variational autoencoder (pVAE): this mode generates designs - MeshGraphNet & Energy-informed Graph Transformer: this model learn physics

</details>

### Draft page 3

![HIPPO draft page 3 with original figures](docs/hippo-draft-figures/slide-03.jpg)

<details>
<summary>Searchable slide text</summary>

HIPPO (Candidate for model name)

Goal: solve automated design of free-form porous titanium hip implant with AI

Input: Patient CT Output: design STL + predicted shielding + fatigue properties

AI Contribution / Novelty use dense, patient-specific CT image features + graph transformer to guide the generative model’s latent space to align with shielding map then decoder sample from high-score latent regions at “Hotspot” to generate strong design candidates

Prior work already covers - porous-stem optimization - AI shielding prediction - property-guided generation

In our work:

1. First to use pretrained CT foundation model (CT-FM) with property-guide variational autoencoder (Conditional pVAE)

2. We use energy-informed graph transformer as “property guidance module” as joint loss function to encode latent features to predict shielding map thus organize latent space to be “physically grounded”

3. Transformer-based decoder sample high-score regions in latent space to decode for signed distance generator to “generate free-form porous implant design”

</details>

### Draft page 4

![HIPPO draft page 4 with original figures](docs/hippo-draft-figures/slide-04.jpg)

<details>
<summary>Searchable slide text</summary>

HIPPO

Generative Design of Free-Form Porous Ti-6Al-4V Hip Stems

From patient CT to Porous lattice design using AI

Keyword: Porosity Optimization of Titanium implant

From patient CT to several free-form stem candidates

Designed for preclinical engineering evaluation

</details>

### Draft page 5

![HIPPO draft page 5 with original figures](docs/hippo-draft-figures/slide-05.jpg)

<details>
<summary>Searchable slide text</summary>

HIPPO

Shielding-Guided Automated Design of Porous Titanium Hip Implant from Patient CT using Deep Learning

To solve stress shielding effect by implant porous design

Research proposal

</details>

### Draft page 6

![HIPPO draft page 6 with original figures](docs/hippo-draft-figures/slide-06.jpg)

<details>
<summary>Searchable slide text</summary>

PROBLEM

Today’s challenge of hip implant : stress shielding

The design challenge is to limit bone unloading while maintaining stem strength and fixation.

Bone and implant share the load

When the stem carries more, the nearby bone can carry less.

Engineers call this "stress shielding"

Porosity can change that load transfer! while trade-off for strength and stability.

The stem must fit, stay stable and carry repeated load while the bone still does its share.

</details>

### Draft page 7

![HIPPO draft page 7 with original figures](docs/hippo-draft-figures/slide-07.jpg)

<details>
<summary>Searchable slide text</summary>

WHY PERSONALIZED DESIGN Clinical Implication

Stress shielding causes localized bone loss (osteopenia or bone resorption) around an orthopedic or dental implant because a stiff implant takes on most of the mechanical load instead of letting the nearby bone carry its normal share. Following Wolff's law, bone needs regular mechanical stress to stay strong and dense; when that stress drops, the body breaks down bone tissue in the under-loaded area. [1, 2, 3, 4, 5]

Key Effects of Stress Shielding •Reduced bone density: Surrounding bone thins and weakens (cortical atrophy or demineralization), especially in areas shielded from weight-bearing or normal forces. [1, 2, 3] •Implant loosening (aseptic loosening): Significant bone loss at the bone-implant interface can reduce support and stability over time, sometimes contributing to loosening without infection. [1, 2] •Higher fracture risk: Thinner, weakened bone around an implant, or after a bone plate is removed, can raise the risk of periprosthetic fracture or refracture. [1, 2, 3] •More complex revision surgery: If an implant eventually needs to be replaced, lost bone stock can make the follow-up procedure harder.

Intact load transfer

Solid stem

The femur carries the joint load

The stem can bypass some bone loading

</details>

### Draft page 8

![HIPPO draft page 8 with original figures](docs/hippo-draft-figures/slide-08.jpg)

<details>
<summary>Searchable slide text</summary>

Introduction

</details>

### Draft page 9

![HIPPO draft page 9 with original figures](docs/hippo-draft-figures/slide-09.jpg)

<details>
<summary>Searchable slide text</summary>

Abstract

From patient CT to personalized porous implant design

AI move strongest candidates to expensive tests sooner

STL

free-form STL with property prediction

Start with patient’s anatomy

AI generate porous design

CT images and a fitted envelope

Shielding guided generative AI

Shielding, fatigue and movement prediction

Input: one patient CT Output: STL designs and a predicted mechanics report.

</details>

### Draft page 10

![HIPPO draft page 10 with original figures](docs/hippo-draft-figures/slide-10.jpg)

<details>
<summary>Searchable slide text</summary>

USE CASE From one CT to a shortlist worth testing

The preclinical design problem is deciding which pore geometries deserve expensive FE and bench tests.

One patient CT

See the load-transfer trade-off Verify finalists

Several free-form interiors

Potential application: prioritize printed prototypes for preclinical testing, with a map that an engineer can inspect.

</details>

### Draft page 11

![HIPPO draft page 11 with original figures](docs/hippo-draft-figures/slide-11.jpg)

<details>
<summary>Searchable slide text</summary>

WHO BENEFITS

Generated candidates supports three decisions

The first use is preclinical implant development.

Clinicians

See where a design changes loading around the bone.

Engineers

Choose which candidates to simulate in detail and print for testing.

R&D leaders and investors

Test whether fewer design cycles reach the same engineering target.

Clinicians help judge anatomical relevance. R&D teams can measure savings in design and FE work.

</details>

### Draft page 12

![HIPPO draft page 12 with original figures](docs/hippo-draft-figures/slide-12.jpg)

<details>
<summary>Searchable slide text</summary>

Dataset

</details>

### Draft page 13

![HIPPO draft page 13 with original figures](docs/hippo-draft-figures/slide-13.jpg)

<details>
<summary>Searchable slide text</summary>

DATASET Real anatomy paired with simulated mechanics

HFValid links CT anatomy, candidate geometry and finite-element targets.

101 real patient CTs

24 porous recipes + 1 solid

10,100 coarse FE scenarios

Anatomy and attenuation

Gyroid and Diamond per femur

Regional shielding and interface force

71 Train 15 Validation 15 Test

Separate experimental references. The 101 cases are split at the patient level.

</details>

### Draft page 14

![HIPPO draft page 14 with original figures](docs/hippo-draft-figures/slide-14.jpg)

<details>
<summary>Searchable slide text</summary>

CT FEATURES What HIPHOP reads from a real femur CT

HFValid Pat027 in three planes and a rendered segmentation surface.

HU volume Femur ROI CT-FM embedding CT-conditioned latents

</details>

### Draft page 15

![HIPPO draft page 15 with original figures](docs/hippo-draft-figures/slide-15.jpg)

<details>
<summary>Searchable slide text</summary>

ENGINEERING OUTPUTS

The 3D map reveals mechanical properties

Bone unloading

Stem stress

Change relative to

Where titanium sees

the intact femur

higher stress

</details>

### Draft page 16

![HIPPO draft page 16 with original figures](docs/hippo-draft-figures/slide-16.jpg)

<details>
<summary>Searchable slide text</summary>

PROBLEM / MOTIVATION

Nearly the same total shielding, different locations

Pat027, two simulated free-form stems under the same 1,800 N axial load and stiff contact.

18.18%

17.92%

Total unloading

Total unloading

11.41 pp

14.07 pp

Proximal contribution

Proximal contribution

Free-form 102700

Free-form 102701

0 18.0 kJ/m³

</details>

### Draft page 17

![HIPPO draft page 17 with original figures](docs/hippo-draft-figures/slide-17.jpg)

<details>
<summary>Searchable slide text</summary>

GEOMETRY DATASET Nonperiodic pores vary throughout three dimensions

The generator samples continuous spatial fields within a patient-shaped envelope.

Shown: four of 12 checked stem STLs. Generated pore structures vary without selecting a lattice family or stored design.

</details>

### Draft page 18

![HIPPO draft page 18 with original figures](docs/hippo-draft-figures/slide-18.jpg)

<details>
<summary>Searchable slide text</summary>

LATTICE CATALOGUE Six stem geometries from the same patient

One matched solid envelope, two gradient directions and two porous lattice families.

Solid control

Gyroid 28% to 56%

Gyroid 56% to 28%

Diamond 50%

Diamond 28% to 56%

Gyroid 58%

Matched envelope

Whole porous zone

Whole porous zone

Uniform

Proximal zone only

Uniform

</details>

### Draft page 19

![HIPPO draft page 19 with original figures](docs/hippo-draft-figures/slide-19.jpg)

<details>
<summary>Searchable slide text</summary>

PRIOR WORK AND DATA / GEOMETRY DATASET

One femur can support several pore architectures

Pat027 examples share the same stem envelope and vary the nonperiodic internal geometry.

Broadband random field Axial channels Axial density grading Transverse channels

The new designs vary pore direction and longitudinal filling. All examples shown use the actual stored 0.4 mm masks.

</details>

### Draft page 20

![HIPPO draft page 20 with original figures](docs/hippo-draft-figures/slide-20.jpg)

<details>
<summary>Searchable slide text</summary>

LATTICE GRADING A gradient changes where the lattice is dense

Actual cut planes from three benchmark candidate geometries.

Gyroid 28% to 56%

Gyroid 56% to 28%

Diamond 28% to 56%

Full graded zone

Reversed gradient

Proximal-only porous zone

</details>

### Draft page 21

![HIPPO draft page 21 with original figures](docs/hippo-draft-figures/slide-21.jpg)

<details>
<summary>Searchable slide text</summary>

FE CASE STUDY Low shielding can trade off against fatigue

Pat027 across four modeled conditions. Regional bars use one matched scenario.

Regional unloading contributions (pp) Fatigue utilization

Distal Middle Proximal

Solid control 56.5% 0.30 Passes

Gyroid 28% to 56% 29.2% 0.99 Passes

Gyroid 56% to 28% 23.3% 1.26 Fails

Diamond 50% 37.1% 0.98 Passes

Bars use axial loading with compliant contact. The fatigue screen uses the worst of all four conditions.

</details>

### Draft page 22

![HIPPO draft page 22 with original figures](docs/hippo-draft-figures/slide-22.jpg)

<details>
<summary>Searchable slide text</summary>

FE FIELD ATLAS Bone strain-energy loss maps show where load shifts

Actual FE predictions overlaid on the same CT plane and color scale.

Axial load at 1,800 N, compliant interface, 4 mm FE pitch. Higher values indicate greater local unloading.

</details>

### Draft page 23

![HIPPO draft page 23 with original figures](docs/hippo-draft-figures/slide-23.jpg)

<details>
<summary>Searchable slide text</summary>

ML

</details>

### Draft page 24

![HIPPO draft page 24 with original figures](docs/hippo-draft-figures/slide-24.jpg)

<details>
<summary>Searchable slide text</summary>

ARCHITECTURE HIPPO learns a 3D map of bone unloading

The graph predicts where bone unloads and screens mechanical risks before mesh decoding.

FE data

Dense FE targets

Bone unloading, fatigue, micromotion

CT and candidate Matched intact and implanted FE

Joint learning

Shielding-guided conditional pVAE

Field reconstruction loss

Adapter

3D stem encoder Spatial code Implicit SDF decoder

CT-FM

Patient CT

Trainable

Pretrained and frozen

Energy-informed graph transformer Joint FE loss CT graph + spatial code

CT-only design

CT only CT-FM + adapter Sample codes Same graph scores Select hotspots Same SDF decoder STL and predicted map

Lower unloading guides selection. Fatigue utilization and micromotion constrain the shortlist. Verify finalists with FE.

</details>

### Draft page 25

![HIPPO draft page 25 with original figures](docs/hippo-draft-figures/slide-25.jpg)

<details>
<summary>Searchable slide text</summary>

ARCHITECTURE DETAIL How FE labels shape the latent space

The graph learns to predict regional unloading. At inference, it scores nearby latent codes before any stem is decoded.

01

Matched FE simulations

Distal Middle Proximal

Regional FE label rFE

Intact and implanted

Positive energy loss vs.

FE dataset

Patient CT + graded lattice

intact

CT features +

Transformer

Reconstruction loss Known vs. decoded recipe

known recipe Design encoder z

decoder

02

Energy-informed graph transformer Activity loss = Huber(r̂(z), rFE) Compare predicted vs. FE regional unloading

Joint training

FE gradient flows through graph →z →encoder

Latent hotspot sampling before decoding

1 Score starting designs 2 Try small variations 3 Rescore and select

03

STL

Decode selected z

CT-only design

Patient CT only

Use stored training recipes

Rank by predicted unloading Near good starting designs Favor higher scores

Rose marks promising design codes. The point clouds are schematic.

STL + regional prediction

Gyroid or Diamond

CT-FM frozen Trainable encoder, decoder and graph Solid arrows: forward flow / Dashed arrow: training gradient

</details>

### Draft page 26

![HIPPO draft page 26 with original figures](docs/hippo-draft-figures/slide-26.jpg)

<details>
<summary>Searchable slide text</summary>

TRAINING DESIGN One spatial code for geometry and mechanics

Use dense supervision for load transfer and explicit constraints for mechanical screening.

SDF zero surface →STL

Coordinate MLP

Training stem 3D patch transformer Spatial design code

Graph transformer

Dense map + mechanical screens

Joint loss SDF reconstruction + latent regularization + dense FE error + fatigue and motion error

The coordinate decoder can represent irregular pores. Graded TPMS is a separate benchmark control.

</details>

### Draft page 27

![HIPPO draft page 27 with original figures](docs/hippo-draft-figures/slide-27.jpg)

<details>
<summary>Searchable slide text</summary>

WHY THIS IS INVERSE DESIGN The mechanical goal guides which stems we try

The clinician supplies a CT. The research protocol sets the mechanical goal and engineering checks.

TRAINING

Learn from known stems

CT + known lattice Adapter + encoder FE-trained scorer Decoder FE loading labels

INVERSE DESIGN

Use the trained blocks

STL

Patient CT only Same adapter

and encoder Try design variations Score the goal Same decoder →STL + regional prediction

Fixed goal: limit bone unloading and screen stem fatigue and interface motion. FE checks the shortlist.

</details>

### Draft page 28

![HIPPO draft page 28 with original figures](docs/hippo-draft-figures/slide-28.jpg)

<details>
<summary>Searchable slide text</summary>

MODEL / ARCHITECTURE DETAIL

The graph reads anatomy and local design features

The network scores a coarse bone-to-stem graph before an STL exists.

Local latent features

Bone and fitted stem envelope Coarse bone-stem graph

Dense field and constraint heads

Use only CT, code-derived features and modeled load inputs. Train against FE energy fields and mechanical screens.

</details>

### Draft page 29

![HIPPO draft page 29 with original figures](docs/hippo-draft-figures/slide-29.jpg)

<details>
<summary>Searchable slide text</summary>

LATENT GUIDANCE FE supervision shapes the design latent

A frozen CT encoder provides anatomy. A trainable adapter and conditional autoencoder learn the design representation.

Reconstruct family and grading

Patient CT Frozen CT-FM Trainable CT adapter

Design latent z

Predict FE shielding and feasibility

Training lattice

FE loss backpropagates through z and the trainable adapters

</details>

### Draft page 30

![HIPPO draft page 30 with original figures](docs/hippo-draft-figures/slide-30.jpg)

<details>
<summary>Searchable slide text</summary>

MODEL / TRAINING SETUP

Warm up the shape code, then learn mechanics jointly

Starting settings for the first experiment. Select checkpoints on validation patients.

Frozen CT-FM

Geometry warm-up

Joint optimization

SegResEncoder features

SDF reconstruction, up to 50 epochs

Dense field and constraints, up to 100 epochs

8 × 8 × 8 latent grid, 32 channels, AdamW at 0.0003, three seeds

Warm up geometry before joint mechanics supervision. Freeze tuning decisions using only train and validation patients.

</details>

### Draft page 31

![HIPPO draft page 31 with original figures](docs/hippo-draft-figures/slide-31.jpg)

<details>
<summary>Searchable slide text</summary>

MODEL / CONSTRAINED DECODING

Sample feasible hotspots before decoding meshes

The fixed study objective minimizes worst-case bone unloading across modeled conditions.

CT only Sample codes Score mechanics Keep hotspots STL + shielding

Prediction margins come from validation residuals. Rank by low predicted unloading.

Reject codes predicted to exceed fatigue or motion limits. Select low-shielding, distinct candidates and re-solve with FE.

</details>

### Draft page 32

![HIPPO draft page 32 with original figures](docs/hippo-draft-figures/slide-32.jpg)

<details>
<summary>Searchable slide text</summary>

INFERENCE Sample near high-scoring recipe embeddings

HIPHOP uses its FE-trained graph to choose which proposed codes to decode and which stems to return.

Encode starting designs

Sample high-utility codes

Decode the selected codes

Use the patient CT with stored recipes

Perturb and rescore with the graph

Export matching STL and prediction

Score = −weighted regional unloading + α log P(feasible)

Report regional shielding in physical units or normalized FE contributions. Apply the fixed engineering screens.

</details>

### Draft page 33

![HIPPO draft page 33 with original figures](docs/hippo-draft-figures/slide-33.jpg)

<details>
<summary>Searchable slide text</summary>

ACTIVITY GUIDANCE The graph predicts regional unloading from the latent code

Direct finite-element supervision teaches the scorer what to favor during the latent search.

Distal

Middle

Proximal

CT-conditioned design latent Energy-informed graph transformer Predicted regional unloading

The graph uses an anatomy and stem-envelope representation built from the CT and candidate code.

</details>

### Draft page 34

![HIPPO draft page 34 with original figures](docs/hippo-draft-figures/slide-34.jpg)

<details>
<summary>Searchable slide text</summary>

LEARNING OBJECTIVE Reconstruction and activity guidance share the latent

Optimize geometry reconstruction and regional FE prediction jointly.

Known lattice recipe Shared design latent Regional FE supervision

L = Lreconstruction + λ Lactivity

Reconstruction learns lattice family and grading. The activity term trains the graph and shapes the latent.

</details>

### Draft page 35

![HIPPO draft page 35 with original figures](docs/hippo-draft-figures/slide-35.jpg)

<details>
<summary>Searchable slide text</summary>

Eval

</details>

### Draft page 36

![HIPPO draft page 36 with original figures](docs/hippo-draft-figures/slide-36.jpg)

<details>
<summary>Searchable slide text</summary>

EVALUATION Hold out patients and lattice recipes

All designs from one patient stay in the same split.

71 Train 15 Validation 15 Test

Held-out anatomy Held-out recipe combinations Fine-mesh FE verification

</details>

### Draft page 37

![HIPPO draft page 37 with original figures](docs/hippo-draft-figures/slide-37.jpg)

<details>
<summary>Searchable slide text</summary>

PUBLISHED COMPARISON METHODS Strong baselines answer different questions

Rerun each compatible method on the same HFValid cases and mechanical objective.

pVAE-CNN

PC-VAE + PPO

MeshGraphNets

Robust Voronoi

Porous latent regression

Surrogate-reward latent search

Mesh message passing

Hip-specific mechanics optimization

Use the same HIPHOP graph

Adapt property target to FE shielding

Match proposals and solve budget

representation

Use the same CT, load and FE metrics

Published numbers use different objectives and datasets. This head-to-head is proposed.

</details>

### Draft page 38

![HIPPO draft page 38 with original figures](docs/hippo-draft-figures/slide-38.jpg)

<details>
<summary>Searchable slide text</summary>

EVALUATION / ML BASELINES

Four comparisons isolate what HIPPO learns

Use the same anatomy, independent FE and engineering criteria across arms.

Imaging Point-MAE CT-FM + adapter

Generation Unguided VAE / latent diffusion Shielding-guided pVAE

Search Random / PC-VAE / PPO Graph-guided hotspots

Supervision Scalar MLP / regional MLP / MPNN / GAT / points Dense FE graph supervision

Match CT information, search budgets and finalist verification. Compare recent search, diffusion and surrogate approaches.

</details>

### Draft page 39

![HIPPO draft page 39 with original figures](docs/hippo-draft-figures/slide-39.jpg)

<details>
<summary>Searchable slide text</summary>

METRICS Verify whether the returned stem meets the objective

Predicted and FE-verified outcomes are reported separately.

Distal

Middle

Proximal

FE verified hit@3

Prediction accuracy

Design and compute

Mechanical screens and fixed regional limits

Proerpties force error

Feasible coverage, regret and FE calls

</details>

### Draft page 40

![HIPPO draft page 40 with original figures](docs/hippo-draft-figures/slide-40.jpg)

<details>
<summary>Searchable slide text</summary>

MODEL / EXTERNAL MEASUREMENTS

Keep published mechanical measurements separate

Published composite-femur experiments give an external point of comparison.

HFValid stem simulations

Different specimens, designs and loading

Naghavi et al. (2023), Figure 5. CC BY 4.0

Published measurements give a separate bench reference. HFValid labels describe independently simulated patients.

</details>

### Draft page 41

![HIPPO draft page 41 with original figures](docs/hippo-draft-figures/slide-41.jpg)

<details>
<summary>Searchable slide text</summary>

EVALUATION / HFVALID BENCHMARK

Compare generation against engineering controls

All methods use the same CT-derived stem envelope and fixed mechanical objective.

Solid stem

Graded TPMS

Direct design ranking

Procedural free-form

Matched envelope

Gyroid and Diamond

Dual-CNN and fixed library

Sample nonperiodic 3D fields

Same bone region, loads and contact assumptions

Include solid, graded TPMS, ranking and procedural controls. Measure per-patient optimization time and FE usage.

</details>

### Draft page 42

![HIPPO draft page 42 with original figures](docs/hippo-draft-figures/slide-42.jpg)

<details>
<summary>Searchable slide text</summary>

EVALUATION / DISCOVERY TEST

Discovery requires a better verified trade-off

A new pore pattern must work on a held-out femur under independent FE.

Fatigue utilization

Fatigue constraint

Compare with the closest training shapes

Bone unloading

Schematic trade-off. Preferred designs lie near the lower left.

Measure how distinct each feasible new geometry is. Require a better FE trade-off against strong baselines.

</details>

### Draft page 43

![HIPPO draft page 43 with original figures](docs/hippo-draft-figures/slide-43.jpg)

<details>
<summary>Searchable slide text</summary>

TRANSLATION / BUSINESS ENTRY

Start with implant R&D teams

A paid feasibility pilot is the proposed first commercial test.

Design partner

Orthopedic implant manufacturer

Blinded comparison

Current workflow against HIPPO

Decision evidence

Time, FE calls and passing designs

Proposed buyer: implant R&D engineering teams. Agree on pass criteria and measure cost before scaling.

</details>

### Draft page 44

![HIPPO draft page 44 with original figures](docs/hippo-draft-figures/slide-44.jpg)

<details>
<summary>Searchable slide text</summary>

TRANSLATION / VALIDATION ROADMAP

Earn confidence in three stages

The engineering evidence determines when the work moves forward.

Workflow evaluation

Engineering time and passing designs

Manufacturing checks

Printed geometry and bench fatigue

Simulation benchmark

Held-out anatomy and matched FE

Check numerical stability before making physical prototypes. Validate printed geometry and mechanical behavior independently.

</details>

### Draft page 45

![HIPPO draft page 45 with original figures](docs/hippo-draft-figures/slide-45.jpg)

<details>
<summary>Searchable slide text</summary>

REFERENCES Research and data sources

Complete source links are in the speaker notes.

GRAPE-LM

CT-FM

pVAE and PC-VAE

Activity-guided latent design

3D CT representation

Property-guided design

Energy-informed graph transformer

HFValid

MeshGraphNets

Spatial mechanics

Real femur CT cases

Mesh-based simulation

</details>

### Draft page 46

![HIPPO draft page 46 with original figures](docs/hippo-draft-figures/slide-46.jpg)

<details>
<summary>Searchable slide text</summary>

TRANSLATION / PARTNERSHIP ASK

Run a blinded implant design challenge

The test is whether a better shortlist reaches the same engineering standard faster.

Bring one implant R&D team and one independent test lab.

Agree on comparable patients, fatigue and motion constraints, and a blinded verification budget.

Output: a decision on which prototypes deserve physical testing.

Recruit an implant R&D partner and independent lab. Measure verified success and total time on the same cases.

</details>

## Other research

The previous pelvic completion project is documented in the [archive](archive/pelvic-completion/README.md).
