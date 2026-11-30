# SEAGAN: Domain-Specific and Edge-Aware Graph Attention Network for Identifying Biochemical Limitation States in Photosynthetic A–Ci Curves

SEAGAN labels every point of a C3 A–Ci curve with the process that limits it: Rubisco activity (Ac), RuBP regeneration (Aj), or triose phosphate utilization (Ap). It treats each curve as a graph of its points, with only `Ci` and `Anet` on the nodes and FvCB-consistency residuals on the edges, and a learned gate scales every message by these residuals.

This repository contains the trained weights of the eight learned models of the final evaluation, one notebook per model to load and test them, and the 4,000 synthetic test curves of the study. The notebooks reproduce the test scores of the paper (Table 6 and Supplementary Table S5). All code runs from this folder, and nothing has to be installed apart from the Python packages in `requirements.txt`.

![Workflow of the study](figures/workflow.png)

*Workflow of the study: synthetic and measured curves, the graph of every curve, the choice of the graph network on the validation set (stage 1), and the comparison of SEAGAN with sequence, feature-based, and rule- and fit-based methods (stage 2).*

## The task

The A–Ci curve relates the net CO2 assimilation rate (`Anet`) to the intercellular CO2 concentration (`Ci`) and is used to estimate the parameters of the Farquhar–von Caemmerer–Berry (FvCB) model. `Anet` is the minimum of three rates, so each point of the curve is limited by one process:

<p align="center"><img src="figures/ACi_C3.png" alt="Schematic C3 A-Ci curve with the three limitation regimes" width="480"></p>

*Schematic C3 A–Ci curve. Black circles: measured `Anet`. Solid lines: where each process limits `Anet`; dashed lines: the candidate rates; dotted lines: the transitions.*

The estimation of the FvCB parameters requires knowing which process limits each point, and this is difficult near the transitions, where measurement noise can make the regime ambiguous. SEAGAN identifies the limitation state of each point before, and separately from, the fitting of the parameters.

## From a curve to a graph

Each point of a curve is a node with the observed input `(Ci, Anet)`. Each node is linked in both directions to its four nearest neighbors in `(Ci, Anet)`. Every directed edge `u → v` carries two FvCB-consistency residuals: if `v` were Rubisco-limited (or RuBP-limited), its capacity would predict an assimilation rate at `u`, and the residual is the difference between this prediction and the measured `Anet(u)`:

$$r_{c,uv} = \frac{A_\text{net}(u) - A_\text{net}(v)\,\phi_c(u)/\phi_c(v)}{\max\{\Delta A, 1\}}, \qquad r_{j,uv} = \frac{A_\text{net}(u) - A_\text{net}(v)\,\phi_j(u)/\phi_j(v)}{\max\{\Delta A, 1\}}$$

where $\phi_c$ and $\phi_j$ are the FvCB response factors of the Rubisco- and RuBP-limited rates at the `Ci` of each point, and $\Delta A$ is the range of `Anet` within the curve. A residual close to zero means that the two points are consistent with the same limitation. The residuals need only `Ci`, `Anet`, the leaf temperature, and the kinetic constants, not the photosynthetic parameters of the curve.

![Graph construction and FvCB-consistency residuals](figures/graph_residuals.png)

*(a) kNN graph (k = 4), used by all models in this repository. (b) Auxiliary-signal-guided graph, compared in the ablation study of the paper. (c) An example curve with the edges arriving at one receiver `v`, each labeled with `r_c` (top) and `r_j` (bottom). (d) The edge `u → v` and its two residuals.*

## Model architecture

SEAGAN is a Graph U-Net built from edge-aware graph attention layers. In every one of its six attention layers, a consistency gate (a small network of the two residuals of the edge) multiplies the attention coefficient, so that a neighbor that is inconsistent with the receiver passes less information to it.

![Architectures of the four GAT-based models](figures/architecture.png)

*(a) GAT: two edge-aware attention layers and a linear classifier. (b) GAT-U-Net: six attention layers with two top-k pooling and unpooling steps and additive skip connections. (c) GAT + gate: the GAT of (a) with the consistency gate. (d) SEAGAN: the GAT-U-Net of (b) with the gate in all six attention layers.*

## Models and results

| Notebook | Model | Runs | Loss | Trainable parameters | Macro F1, 4,000 synthetic test curves | Macro F1, 297 measured curves |
|---|---|---|---|---|---|---|
| `1_SEAGAN` | SEAGAN (gated GAT-U-Net) | 30 | WCE | 114,273 | **0.889 ± 0.001** | **0.818 ± 0.008** |
| `2_GAT_gate` | GAT + gate | 30 | CE | 107,853 | 0.882 ± 0.001 | 0.805 ± 0.008 |
| `3_GAT` | GAT | 30 | WCE | 107,587 | 0.858 ± 0.001 | 0.733 ± 0.007 |
| `4_GAT_UNet` | GAT-U-Net | 30 | WCE | 113,475 | 0.875 ± 0.002 | 0.771 ± 0.010 |
| `5_GraphSAGE` | GraphSAGE | 10 | WCE | 9,027 | 0.829 ± 0.001 | 0.725 ± 0.004 |
| `6_BiGRU` | BiGRU | 30 | WF | 100,995 | 0.889 ± 0.001 | 0.748 ± 0.009 |
| `7_CNN1D` | 1-D CNN | 30 | WCE | 25,347 | 0.879 ± 0.001 | 0.728 ± 0.010 |
| `8_Transformer` | Transformer | 30 | CE | 71,427 | 0.885 ± 0.001 | 0.735 ± 0.015 |

Runs: models trained with different random initializations of the weights, on the same training data. Loss: the loss function selected on the validation set (CE: cross-entropy; WCE: class-weighted cross-entropy; WF: class-weighted focal loss). Macro F1-score: mean ± SD over the runs. The sequence models (BiGRU, 1-D CNN, Transformer) receive the points sorted by `Ci`; the predictions of the graph models do not depend on the order of the points.

The measured curves (297 curves of 23 species, with limitation states from published FvCB fits) were used once, without retraining, after the design had been fixed. They are not part of this repository and are available from the repositories of the source studies (Supplementary Table S2). On these curves, the fitting tool plantecophys reached 0.850, PhoTorch 0.741, and the threshold rule of Sharkey et al. 0.494.

![SEAGAN and the established methods on synthetic and measured curves](figures/model_comparison.png)

*Synthetic test macro F1-score against the agreement with the reference labels of the 297 measured curves. (a) All methods (diamonds: rule- and fit-based methods). (b) Every run of the five learned models of the main comparison.*

## Contents

| Folder | Contents |
|---|---|
| `data/` | `test_curves.csv`: the 4,000 synthetic test curves (one row per point) |
| `checkpoints/` | Trained weights of every run of the eight models, one folder per model |
| `seagan_eval/` | Python code: reading the curves, building the model inputs, the network definitions, prediction, and scores |
| `notebooks/` | One notebook per model: load the runs, test them, and plot an example curve |
| `figures/` | Figures of this README, from the paper |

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

The curves were generated with the FvCB model, with the generator settings of the paper (Sections 2.2.1 and 2.2.2, Table 1), and were not used for training or model selection.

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

The models were trained on synthetic curves at 25–35 °C and saturating light with `Ci` up to 1500 ppm, and the residuals use the kinetic constants of the generator at the leaf temperature of each curve.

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
