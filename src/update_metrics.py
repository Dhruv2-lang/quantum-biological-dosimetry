
"""Adds VQC ROC-AUC / inference time and SVM single-fit time to the reports
using the saved VQC weights (no VQC retraining). Run before compare_models.py."""
import os, sys, json, time
import numpy as np, pandas as pd, torch
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
from src.preprocessing import PreprocessingPipeline, DATA_PATH
from src.models_quantum import TrainedQNNWrapper

def update(name, values):
    path = os.path.join(BASE_DIR, "reports", name)
    with open(path) as f:
        data = json.load(f)
    data.update(values)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(name, values)

d = PreprocessingPipeline().fit_and_split(pd.read_csv(DATA_PATH))

weights = torch.load(os.path.join(BASE_DIR, "models", "qnn_weights.pt"), weights_only=True)
vqc = TrainedQNNWrapper(weights)
t0 = time.time()
prob = vqc.predict_proba(d["X_test_pca4"])
inf_time = time.time() - t0
with open(os.path.join(BASE_DIR, "reports", "quantum_metrics.json")) as f:
    saved_acc = json.load(f)["accuracy"]
assert abs(accuracy_score(d["y_test_class"], prob.argmax(1)) - saved_acc) < 1e-3, "weights do not match report"
update("quantum_metrics.json", {
    "roc_auc": round(float(roc_auc_score(d["y_test_class"], prob, multi_class="ovr")), 4),
    "inference_time_seconds": round(inf_time, 4)})

with open(os.path.join(BASE_DIR, "reports", "svm_metrics.json")) as f:
    best = json.load(f)["best_parameters"]
svm = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42, **best)
t0 = time.time()
svm.fit(d["X_train_scaled"], d["y_train_class"])
update("svm_metrics.json", {"single_fit_time_seconds": round(time.time() - t0, 4)})
