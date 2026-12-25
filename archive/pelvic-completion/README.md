# Archived project

This page preserves the previous pelvic completion project description and results.

# Orthopedics Research

| Project | What you will find |
| --- | --- |
| [HIPPO finite element dataset](../../datasets/hippo/README.md) | 281 femoral stem designs and 1,124 simulated outcomes, with Hugging Face Parquet splits, a data dictionary, and validation evidence. |
| [Pelvic Bone Completion](../../PELVIC_README.md) | CT inpainting code, notebook, and evaluation results. |

## Pelvic Bone Completion: Shape and Density from CT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KhanutBJ/orthopedics-research/blob/main/notebooks/pelvis_inpaint.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](../../LICENSE)

A 3D U-Net that looks at a pelvic CT with missing bone and predicts **what the missing bone looked like**:
its **shape** (a bone probability map) and its **density** (Hounsfield units, HU). The shape defines the
implant geometry; the density is meant to guide how porous a patient-specific titanium implant should be.

The model is trained **self-supervised**: ellipsoid defects are cut out of healthy hemi-pelves, and the network
learns to restore the original bone. No manual labels are needed beyond the public bone segmentations.

<p align="center">
  <img src="../../figures/unet_architecture.png" width="100%" alt="3D U-Net architecture">
</p>

### Results

16 held-out test hips, 3 fixed synthetic holes each, single training run (one seed). Mean ± SD over hips.
Both baselines are **told the exact hole**; the model is **not** (it only sees the CT and the retained bone).

| Method | Dice ↑ | HD95 (mm) ↓ | HU error ↓ | Seam error ↓ |
|---|---|---|---|---|
| Mirror (non-AI, contralateral side) | 0.74 ± 0.17 | 6.45 ± 5.43 | 194.59 ± 43.18 | 0.61 ± 0.23 |
| Shape model (non-AI, PCA) | 0.75 ± 0.19 | 5.91 ± 5.13 | 205.30 ± 34.24 | 0.62 ± 0.22 |
| **Ours (3D U-Net)** | **0.82 ± 0.21** | 35.98 ± 33.58 | **140.00 ± 25.19** | **0.26 ± 0.10** |

- Dice: overlap between predicted and true missing bone.
- HD95: 95th-percentile surface distance.
- HU error: mean absolute HU error inside the defect.
- Seam error: error in log-stiffness (E ∝ ρ^1.49) at the bone/implant interface, i.e. how smoothly the predicted
  density joins the remaining bone.

The model is clearly better on overlap, density and seam, and **clearly worse on HD95**: it also predicts some
bone away from the true hole, which inflates the surface distance. That is a known weakness, not hidden.

<p align="center">
  <img src="../../figures/results_bars.png" width="100%" alt="Results bar chart">
</p>
<p align="center">
  <img src="../../figures/qualitative_results.png" width="75%" alt="Qualitative results: truth, prediction, HU error">
</p>

### How it works

| | |
|---|---|
| **Input** | 2 channels: the CT with the hole, and the retained-bone mask (what a segmenter finds on the defective scan). No hole mask, no clicks. |
| **Output** | 2 channels: bone logit and HU / 1000. The implant is the predicted bone (probability > 0.5) that is not already retained. |
| **Network** | 3D U-Net, 4 levels, base width 24, InstanceNorm + LeakyReLU, max-pool down, transposed-conv up, 12.7 M parameters. |
| **Loss** | Weighted BCE + soft Dice around the defect + 2 × L1 on HU inside the defect. |
| **Training** | AdamW (lr 3e-4, wd 1e-4), cosine schedule, batch size 2, mixed precision. 60 epochs, then 5 epochs fine-tuning at lr 1e-4. |
| **Defects** | 1 to 3 random ellipsoids (10 to 32 mm radius), 70 % centred near the acetabulum, bone inside replaced by soft tissue. |

<p align="center">
  <img src="../../figures/synthetic_defects.png" width="85%" alt="Synthetic defect size and example">
</p>

### Data

[TotalSegmentator v2 (small release, Zenodo 10047263)](https://zenodo.org/records/10047263): real CT scans with
expert bone segmentations. `src/prepare.py` crops each hemi-pelvis into a 144³ cube at 2 mm, mirroring right hips to
look like left ones and splitting train/val/test **by subject**.

In the reported run: 110 hemi-pelves from 56 subjects, split into 84 train / 10 val / 16 test. The dataset is
downloaded by the notebook and is not redistributed here. Please cite
Wasserthal et al., *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*,
Radiology: Artificial Intelligence, 2023.

<p align="center">
  <img src="../../figures/dataset_distributions.png" width="90%" alt="Dataset distributions">
</p>

### Repository layout

```
.
├── notebooks/pelvis_inpaint.ipynb   end-to-end run: data, EDA, model, training, evaluation (Colab T4)
├── src/
│   ├── prepare.py       TotalSegmentator -> hemi-pelvis cubes
│   ├── common.py        loading, cropping and resampling helpers
│   ├── defects.py       synthetic defect generator
│   ├── model.py         3D U-Net
│   ├── auto.py          training of the automatic (mask-free) model
│   ├── metrics.py       Dice, HD95, HU error, interface (seam) metrics
│   ├── ssm.py           statistical shape model baseline
│   ├── eval_auto.py     model vs mirror vs shape model on identical holes
│   ├── fig_results.py   qualitative figure
│   ├── evaluate.py, train.py, prompts.py, sil.py    earlier / optional variants, not used for the table above
├── datasets/hippo/      HIPPO finite element benchmark and ML splits
├── figures/             figures produced by the notebook
├── tests/               unit tests and an end-to-end smoke test on synthetic data
├── requirements.txt
└── LICENSE
```

### Quick start

**Colab (recommended):** open the notebook with the badge above, choose a T4 GPU, and run all cells. It downloads
the data, trains (about 60 + 5 epochs) and writes Table 1 and the figures. Set `QUICK = True` in the first cell for a
short test run.

**Local:**

```bash
git clone https://github.com/KhanutBJ/orthopedics-research.git && cd orthopedics-research
pip install -r requirements.txt

cd src
python prepare.py --root /path/to/Totalsegmentator_dataset_small_v201 --out ../data/cubes --size 144
python auto.py --data ../data/cubes --out ../runs/auto2 --epochs 60 --bs 2
python auto.py --data ../data/cubes --out ../runs/ft_plain --epochs 5 --lr 1e-4 --init ../runs/auto2/best.pt
python ssm.py --data ../data/cubes --out ../runs/ssm_small.npz
python eval_auto.py --data ../data/cubes --out ../runs/ev \
    --auto auto=../runs/ft_plain/best.pt --ssm ../runs/ssm_small.npz
```

**Tests:**

```bash
pytest tests                  # model shape and parameter count
bash tests/smoke_test.sh      # fake data -> prepare -> 1 epoch -> shape model -> evaluation, runs on CPU
```

### Limitations

- **Synthetic defects.** Holes are ellipsoids cut from healthy bone. Real revision-surgery defects (osteolysis,
  migration, metal artifact) look different, and nothing here has been tested on real implant cases.
- **Small data, one run.** 110 hemi-pelves from 56 subjects, one split, one seed. The standard deviations are across
  hips, not across training runs.
- **Surface distance.** HD95 is much worse than both baselines (see Results).
- **Density is relative.** HU is not phantom-calibrated, so predicted density is relative to the scanner.
- **No state-of-the-art claim.** There is no established benchmark for completing pelvic bone shape and density
  together. The comparison is against the two common non-AI approaches, mirroring and a statistical shape model.

### License

The pelvic bone completion code is released under the [MIT License](../../LICENSE). TotalSegmentator and HIPPO have their own source attribution. See the [HIPPO dataset card](../../datasets/hippo/docs/dataset-card.md) for its data sources.
