# SEAGAN: Domain-Specific and Edge-Aware Graph Attention Network for Identifying Biochemical Limitation States in Photosynthetic A–Ci Curves

This repository contains the trained learned models compared in the SEAGAN study, the 4,000 synthetic test curves of the study, and one notebook per model that loads its trained runs and tests them on these curves. Each model labels every point of a C3 A–Ci curve with its limitation state: Rubisco (Ac), RuBP regeneration (Aj), or triose phosphate utilization (Ap).

All code runs from this folder. Nothing has to be installed apart from the Python packages in `requirements.txt`.

## Problem description

An A–Ci curve measures how the net CO2 assimilation rate, `Anet`, changes with the intercellular CO2 concentration, `Ci`. In C3 photosynthesis, different parts of the curve are limited by different biochemical processes:

<img src="ACi_C3.png" alt="C3 A-Ci limitation regions" width="520">

- At low `Ci`, photosynthesis is usually limited by **Rubisco** (Ac).
- In the middle region, it is often limited by **RuBP regeneration** (Aj).
- At high `Ci`, it can become limited by **triose phosphate utilization** (Ap), and the curve flattens.

The black dots are measured points. The colored curves are the rates `Ac`, `Aj` and `Ap` of the FvCB model, and the red dashed lines mark where the limiting process changes.

Measured points do not come with labels. Near the transitions, small measurement noise can make the limiting process hard to identify by eye or with simple rules. SEAGAN predicts the limitation state of every point. It treats each curve as a graph: each point is a node with `Ci` and `Anet` as features, each point is linked to its nearest neighbors, and each link carries two FvCB-consistency residuals that say how well the two points agree with being limited by the same process.

![Architectures of the four GAT-based models: (a) GAT, (b) GAT-U-Net, (c) GAT + gate, (d) SEAGAN](SEAGAN_architecture.png)

## Contents

| Folder | Contents |
|---|---|
| `data/` | `test_curves.csv`: the 4,000 synthetic test curves (one row per point) |
| `checkpoints/` | Trained weights of every run of the eight models, one folder per model |
| `seagan_eval/` | Python code: reading the curves, building the model inputs, the network definitions, prediction, and scores |
| `notebooks/` | One notebook per model: load the runs, test them, and plot an example curve |

The code and data of the original submission are kept under the tag [`v1-original-submission`](https://github.com/GitHub-srivastava/SEAGAN/tree/v1-original-submission).

## Models

| Notebook | Model | Runs | Loss | Trainable parameters | Macro F1-score on the 4,000 test curves |
|---|---|---|---|---|---|
| `1_SEAGAN` | SEAGAN (gated GAT-U-Net) | 30 | WCE | 114,273 | 0.889 ± 0.001 |
| `2_GAT_gate` | GAT + gate | 30 | CE | 107,853 | 0.882 ± 0.001 |
| `3_GAT` | GAT | 30 | WCE | 107,587 | 0.858 ± 0.001 |
| `4_GAT_UNet` | GAT-U-Net | 30 | WCE | 113,475 | 0.875 ± 0.002 |
| `5_GraphSAGE` | GraphSAGE | 10 | WCE | 9,027 | 0.829 ± 0.001 |
| `6_BiGRU` | BiGRU | 30 | WF | 100,995 | 0.889 ± 0.001 |
| `7_CNN1D` | 1-D CNN | 30 | WCE | 25,347 | 0.879 ± 0.001 |
| `8_Transformer` | Transformer | 30 | CE | 71,427 | 0.885 ± 0.001 |

Runs: models trained with different random initializations of the weights, on the same training data. Loss: the loss function selected on the validation set (CE: cross-entropy; WCE: class-weighted cross-entropy; WF: class-weighted focal loss). Macro F1-score: mean ± SD over the runs.

The graph models (SEAGAN, GAT + gate, GAT, GAT-U-Net, GraphSAGE) link each point to its four nearest neighbors in (Ci, Anet). In the four GAT-based models, each link carries two FvCB-consistency residuals, which say how well the rate of the neighbor agrees with the rate expected if it were limited by the same process as the point itself. In SEAGAN and GAT + gate, these residuals also drive a gate that reduces the attention given to inconsistent neighbors. The sequence models (BiGRU, 1-D CNN, Transformer) receive the points sorted by Ci.

These are the test curves on which the test scores of the paper were computed (Table 6 and Supplementary Table S5), so the notebooks reproduce those scores. The curves were generated with the generator settings described in the Methods of the paper (Sections 2.2.1 and 2.2.2, Table 1).

## Test curves

`data/test_curves.csv` has one row per point (500 curves of each length from 8 to 15 points, 46,000 points in total):

| Column | Meaning |
|---|---|
| `curve_id` | Curve number |
| `n_points` | Number of points of the curve (8 to 15) |
| `point` | Index of the point within the curve (the points are stored in random order) |
| `Ci_ppm` | Intercellular CO2 concentration (ppm) |
| `Anet_umol_m2_s` | Net CO2 assimilation rate with measurement noise (µmol m⁻² s⁻¹) |
| `Tleaf_C` | Leaf temperature (°C) |
| `label` | True limitation state of the noise-free rates: `Ac`, `Aj`, or `Ap` |

The curves were generated with the FvCB model and were not used for training or model selection. The measured curves of the study are available from the repositories of the source studies (Supplementary Table S2).

## Running the notebooks

Python 3.9 or later is needed. Clone the repository, install the packages, and start Jupyter from the repository folder:

```bash
git clone https://github.com/GitHub-srivastava/SEAGAN.git
cd SEAGAN
python -m pip install -r requirements.txt
jupyter lab
```

Then open any notebook in `notebooks/` and run all cells. Each notebook adds the repository folder to the Python path and imports the local `seagan_eval` code, so it has to be run from inside `notebooks/`. Each notebook runs on a CPU in a few minutes, and on a GPU if one is available.

On Google Colab, open a notebook from GitHub (File → Open notebook → GitHub) and run this cell before the others:

```python
!git clone https://github.com/GitHub-srivastava/SEAGAN.git
%cd SEAGAN/notebooks
!pip install torch_geometric
```

## Labeling new curves

Write the curves in the format of `data/test_curves.csv` (the `label` column can be any of the three states if the true states are unknown) and use the code of a notebook with that file. From a script or notebook outside the repository, add the repository folder to the Python path first:

```python
import sys
sys.path.insert(0, "path/to/SEAGAN")            # folder of this repository

import seagan_eval as S
curves = S.load_curves("my_curves.csv")
model, ck = S.load_run("path/to/SEAGAN/checkpoints/SEAGAN/run00.pt")
proba = S.predict_run(model, ck, curves)        # class probabilities of every point
states = [p.argmax(1) for p in proba]           # 0 = Ac, 1 = Aj, 2 = Ap
```

The models were trained on synthetic curves at 25–35 °C and saturating light with Ci up to 1500 ppm, and the residuals use the kinetic constants of the generator at the leaf temperature of each curve.

## Citation

If you use SEAGAN or this repository in a paper, thesis, report, or software, please cite:

```bibtex
@misc{srivastava2026seagan,
  title = {SEAGAN: Domain-Specific and Edge-Aware Graph Attention Network for Identifying Biochemical Limitation States in Photosynthetic A--Ci Curves},
  author = {Srivastava, Antriksh and Kar, Soumyashree},
  year = {2026},
  eprint = {2606.19623},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2606.19623}
}
```

See [CITATION.cff](CITATION.cff) for the citation metadata.

## License

See [LICENSE](LICENSE). The code is released under the MIT License: you can use, modify, and share it. Citation does not replace the license, but it is the expected practice when this work helps your research or software.
