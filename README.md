# SEAGAN: Domain-Specific and Edge-Aware Graph Attention Network for Identifying Biochemical Limitation States in Photosynthetic A–Ci Curves

This repository contains the trained SEAGAN model and the seven other learned models of the study, the code to run them, and one notebook per model. Each model labels every point of a C3 A–Ci curve with the process that limits it: Rubisco activity (`Ac`), RuBP regeneration (`Aj`), or triose phosphate utilization (`Ap`). The models need only `Ci`, `Anet`, and the leaf temperature of each curve.

<p align="center"><img src="figures/ACi_C3.png" alt="Schematic C3 A-Ci curve with the three limitation states" width="420"></p>

All code runs from this folder. Nothing has to be installed apart from the Python packages in `requirements.txt`.

## Contents

| Folder | Contents |
|---|---|
| `notebooks/` | One notebook per model: load the trained runs, label the test curves, score them, and plot an example curve |
| `checkpoints/` | Trained weights of every run of the eight models, one folder per model |
| `seagan_eval/` | Python code: reading the curves, building the model inputs, the network definitions, prediction, and scores |
| `data/` | `test_curves.csv`: the 4,000 synthetic test curves of the study (one row per point) |
| `generator/` | The generator of the synthetic curves, and a script that writes the dataset of the study |
| `figures/` | Figures of this README |

## Models

| Notebook | Model | Name in the code | Checkpoint folder | Input | Runs |
|---|---|---|---|---|---|
| `1_SEAGAN` | SEAGAN (gated GAT-U-Net) | `"SEAGAN"` | `SEAGAN` | graph with residuals | 30 |
| `2_GAT_gate` | GAT + gate | `"GAT + gate"` | `GAT_gate` | graph with residuals | 30 |
| `3_GAT` | GAT | `"GAT"` | `GAT` | graph with residuals | 30 |
| `4_GAT_UNet` | GAT-U-Net | `"GAT-U-Net"` | `GAT_UNet` | graph with residuals | 30 |
| `5_GraphSAGE` | GraphSAGE | `"GraphSAGE"` | `GraphSAGE` | graph without edge input | 30 |
| `6_BiGRU` | BiGRU | `"BiGRU"` | `BiGRU` | points sorted by `Ci` | 30 |
| `7_CNN1D` | 1-D CNN | `"1-D CNN"` | `CNN1D` | points sorted by `Ci` | 30 |
| `8_Transformer` | Transformer | `"Transformer"` | `Transformer` | points sorted by `Ci` | 30 |

Runs: the same model trained with different random initializations of the weights. Each checkpoint (`checkpoints/<folder>/runNN.pt`) stores the trained weights and the statistics used to standardize the inputs, so new curves are standardized exactly as in training.

The inputs are built by `seagan_eval` from `Ci`, `Anet`, and the leaf temperature:

- **Graph models:** each point is a node with `(Ci, Anet)`, linked in both directions to its four nearest neighbors in `(Ci, Anet)`. In the four GAT-based models, every edge carries two FvCB-consistency residuals, which say how well the neighbor agrees with being limited by the same process (Rubisco or RuBP regeneration) as the point itself. In SEAGAN and GAT + gate, the residuals also drive a gate that reduces the attention given to inconsistent neighbors. The points can be supplied in any order.
- **Sequence models:** the points are sorted by `Ci` and zero-padded to the longest curve, and the predictions are returned in the original order of the points.

![Architectures of the four GAT-based models](figures/architecture.png)

*(a) GAT. (b) GAT-U-Net. (c) GAT + gate. (d) SEAGAN: the GAT-U-Net with the consistency gate in all six attention layers.*

## Setup

Python 3.9 or later is needed. Clone the repository and install the packages:

```bash
git clone https://github.com/GitHub-srivastava/SEAGAN.git
cd SEAGAN
python -m pip install -r requirements.txt
```

The models run on a CPU, and on a GPU if one is available.

## Running the notebooks

Start Jupyter from the repository folder, open any notebook in `notebooks/`, and run all cells:

```bash
jupyter lab
```

Each notebook adds the repository folder to the Python path and imports the local `seagan_eval` code, so it has to be run from inside `notebooks/`. A notebook

1. reads the test curves (`data/test_curves.csv`),
2. loads the first trained run of its model and prints the network,
3. labels every point of the test curves with this run and scores the labels,
4. scores every run of the model, and
5. plots one test curve with the true and the predicted state of each point.

To use another curve file, change the path in step 1. Each notebook takes a few minutes on a CPU.

On Google Colab, open a notebook from GitHub (File → Open notebook → GitHub) and run this cell before the others:

```python
!git clone https://github.com/GitHub-srivastava/SEAGAN.git
%cd SEAGAN/notebooks
!pip install torch_geometric
```

## Generating the synthetic curves

`generator/fvcb_generator.py` computes each curve from the FvCB model on a dense `Ci` grid (20–1500 ppm), labels every grid point with the process of lowest rate, selects 8 to 15 points, and adds Gaussian noise (SD: 4% of the curve-mean noise-free `Anet`) to `Anet`. Parameter sets are drawn from a scrambled Sobol sequence within the ranges of Table 1 of the paper and kept only if the dense curve contains all three states. The points are selected either one per `Ci` bin (the selected points must contain `Ac` and `Aj`) or at random (all three states required), each for about half of the curves.

`generator/make_dataset.py` writes the 20,000 curves of the study (2,500 of each length, split 60/20/20 into training, validation, and test curves), and with `--protocol` also the 1,000 protocol curves, whose points are sampled at the set points 400, 300, 200, 100, 50, 400, 600, 800, 1000, 1200, and 1500 ppm and stored in measurement order:

```bash
python generator/make_dataset.py --out generated --protocol
```

It takes about 20 s. With the default seed, `generated/test_curves.csv` contains the same curves as `data/test_curves.csv`. The files have the format described below, with the noise-free rate as an extra column, and `*_parameters.csv` gives the parameters of each curve. Use `--seed` for a new dataset and `--n-total` for another size.

## Labeling your own curves

Write the curves in a CSV file with one row per point and these columns:

| Column | Meaning |
|---|---|
| `curve_id` | Curve number |
| `point` | Index of the point within the curve |
| `Ci_ppm` | Intercellular CO2 concentration (ppm) |
| `Anet_umol_m2_s` | Net CO2 assimilation rate (µmol m⁻² s⁻¹) |
| `Tleaf_C` | Leaf temperature (°C), the same on every row of a curve |
| `label` | Known limitation state (`Ac`, `Aj`, or `Ap`); if the states are unknown, write any of the three |

Other columns are ignored. `data/test_curves.csv` is an example of this format (with an extra column, `n_points`). Then label the points with one run of a model:

```python
import sys
sys.path.insert(0, "path/to/SEAGAN")            # folder of this repository

import seagan_eval as S
curves = S.load_curves("my_curves.csv")
model, ck = S.load_run("path/to/SEAGAN/checkpoints/SEAGAN/run00.pt")
proba = S.predict_run(model, ck, curves)        # class probabilities of every point, one array per curve
states = [p.argmax(1) for p in proba]           # 0 = Ac, 1 = Aj, 2 = Ap
```

The probabilities and states of each curve are in the order of its `point` column. To use another model, load a checkpoint from its folder (for example `checkpoints/BiGRU/run00.pt`). `S.list_runs("path/to/SEAGAN/checkpoints", "SEAGAN")` returns the checkpoints of all runs of a model, using the names in the code of the table above.

If the true states are known, `S.scores(curves, states)` returns the macro F1-score, the accuracy, the F1-score of each state, and the share of curves with every point labeled correctly. `S.evaluate_model("path/to/SEAGAN/checkpoints", "SEAGAN", curves)` returns these scores for every run of a model.

The models were trained on synthetic C3 curves of 8 to 15 points at 25–35 °C and saturating light, with `Ci` up to 1500 ppm. The residuals use the kinetic constants of the curve generator at the leaf temperature of each curve, an atmospheric pressure of 101.325 kPa, and an O2 partial pressure of 210 mbar.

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

See [LICENSE](LICENSE). The code is released under the MIT License: you can use, modify, and share it.
