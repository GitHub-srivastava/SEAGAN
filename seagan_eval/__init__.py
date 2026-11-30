"""Load the trained models of the SEAGAN study and test them on synthetic A-Ci curves.

The package has four parts:
    data      read the test curves and turn them into model inputs (graphs or padded sequences)
    models    the network definitions of the eight learned models
    predict   load a checkpoint and return the predicted limitation state of every point
    metrics   macro F1-score, accuracy, per-class F1-score and exact-curve rate
"""
from .data import CLASSES, load_curves, curve_graphs, curve_sequences
from .models import MODEL_INFO, build_model
from .predict import load_run, list_runs, predict_run, evaluate_model
from .metrics import scores

__all__ = ["CLASSES", "load_curves", "curve_graphs", "curve_sequences", "MODEL_INFO", "build_model",
           "load_run", "list_runs", "predict_run", "evaluate_model", "scores"]
