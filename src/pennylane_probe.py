"""Sonda do PennyLane: um VQC supera o baseline tabular neste dataset?

Rodar da raiz: .venv/bin/python src/pennylane_probe.py

Protocolo honesto:
- mesmas dobras StratifiedKFold(5, seed) da ablation;
- features numericas do baseline (9 colunas), padronizadas e clipadas;
- subamostra de TREINO fixa (max 600 linhas) porque um VQC de 9 qubits em CPU
  nao processa 6.954 linhas x epocas dentro de tempo util. A validacao NAO e
  subamostrada, entao a comparacao e justa entre VQC e logistica;
- piso de comparacao: regressao logistica na MESMA subamostra, mesmas dobras.

Se o VQC nao bater esse piso, o veredito e "nao usar", com numero.
Grava reports/pennylane_probe.json a cada seed.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from cv import make_folds
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "pennylane_probe.json"
DATA = ROOT / "data" / "shared"

NUM_FEATS = [
    "Age", "CabNum", "Pos", "CabinCount",
    "log_RoomService", "log_FoodCourt", "log_ShoppingMall", "log_Spa", "log_VRDeck",
]
N_QUBITS = len(NUM_FEATS)
TRAIN_CAP = 300
EPOCHS = 25
SEEDS = [42, 7]


def prepare() -> tuple[np.ndarray, np.ndarray]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X = fs.X_train[[c for c in NUM_FEATS if c in fs.X_train.columns]].to_numpy(float)
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = np.clip(StandardScaler().fit_transform(X), -2, 2)
    return X, fs.y


def make_vqc(seed: int):
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def circuit(weights, x):
        qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
        return qml.expval(qml.PauliZ(0))

    def fit_predict(Xtr, ytr, Xva, rng):
        weight_shape = (2, N_QUBITS, 3)
        weights = rng.normal(0, 0.1, size=weight_shape)
        opt = qml.AdamOptimizer(stepsize=0.1)
        target = 2 * ytr - 1

        for _ in range(EPOCHS):
            def cost(w):
                preds = np.array([circuit(w, row) for row in Xtr])
                return np.mean((preds - target) ** 2)

            weights, _ = opt.step_and_cost(cost, weights)

        preds = np.array([circuit(weights, row) for row in Xva])
        return (preds > 0).astype(int)

    return fit_predict


def main() -> int:
    X, y = prepare()
    results = {
        "n_qubits": N_QUBITS,
        "n_features": len(NUM_FEATS),
        "train_cap": TRAIN_CAP,
        "epochs": EPOCHS,
        "baseline_reference": 0.80962,
        "seeds": [],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"features={len(NUM_FEATS)} qubits={N_QUBITS} cap={TRAIN_CAP} epochs={EPOCHS}")

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        vqc_scores, lr_scores = [], []
        for tri, vai in make_folds(y, seed):
            if len(tri) > TRAIN_CAP:
                tri = rng.choice(tri, size=TRAIN_CAP, replace=False)
            fit_predict = make_vqc(seed)
            vqc_scores.append(
                float(accuracy_score(y[vai], fit_predict(X[tri], y[tri], X[vai], rng)))
            )
            lr = LogisticRegression(max_iter=1000, random_state=seed)
            lr.fit(X[tri], y[tri])
            lr_scores.append(float(accuracy_score(y[vai], lr.predict(X[vai]))))

        entry = {
            "seed": seed,
            "vqc_mean": round(float(np.mean(vqc_scores)), 5),
            "vqc_std": round(float(np.std(vqc_scores)), 5),
            "vqc_folds": [round(s, 5) for s in vqc_scores],
            "logreg_mean": round(float(np.mean(lr_scores)), 5),
            "logreg_std": round(float(np.std(lr_scores)), 5),
        }
        results["seeds"].append(entry)
        print(json.dumps(entry))
        OUT.write_text(json.dumps(results, indent=1) + "\n")

    best_vqc = max(e["vqc_mean"] for e in results["seeds"])
    best_lr = max(e["logreg_mean"] for e in results["seeds"])
    results["best_vqc"] = best_vqc
    results["best_logreg"] = best_lr
    results["verdict"] = (
        "VQC supera a logistica"
        if best_vqc > best_lr
        else "VQC NAO supera a regressao logistica nas mesmas features e dobras"
    )
    OUT.write_text(json.dumps(results, indent=1) + "\n")
    print(f"melhor VQC={best_vqc:.5f} | melhor logreg={best_lr:.5f} | baseline={0.80962}")
    print(f"veredito: {results['verdict']}")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
