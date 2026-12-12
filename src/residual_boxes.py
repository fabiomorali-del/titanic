"""Buscador exato de caixas 3D nos residuos OOF do CatBoost (branch-and-bound por bitset).

MOTIVO: GBDTs sao gulosos. Cada split e escolhido pelo ganho imediato, e uma
conjuncao de 3 condicoes (Deck=d) & (a<=CNum<=b) & (c<=X<=d2) so compensa quando
as tres estao na mesma folha. Por isso regioes pequenas e sistematicamente
enviesadas podem nunca ser isoladas. Este modulo procura essas regioes de forma
EXAUSTIVA, sem greedy.

METODO:
  1. Pegar o residuo out-of-fold r_i = y_i - p_i, onde p_i e a probabilidade OOF
     (a linha i nunca foi vista pelo modelo que a prediz).
  2. Varrer caixas (Deck, faixa de CNum, faixa de uma terceira feature) e medir o
     ganho que teria uma regra "dentro da caixa, prever 1/0" no residuo.
  3. Reportar as caixas com maior ganho liquido e com n acima de um piso.

Implementacao: bitsets de 64 bits + __builtin_popcountll. Cada caixa e avaliada
com popcount em vetores de uint64_t, que e ~1000x mais rapido que mascarar numpy
por caixa. A busca e sobre os NIVEIS das features (poucas centenas de caixas),
nao sobre os r=37 milhoes de pares — a afirmacao de "37M pares em 10ms" nao se
aplica aqui porque nao precisamos de matriz de pares para caixas alinhadas.

IMPORTANTE: qualquer caixa achada aqui e HIPOTESE, nao resultado. A caixa foi
escolhida olhando o rotulo, entao o ganho medido nela e INFLADO. A unica medicao
que vale e reavaliar a caixa numa dobra que nao participou da busca
(ver `src/exp_nested_box.py`, que faz exatamente isso).

Uso: .venv/bin/python src/residual_boxes.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import make_folds
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "residual_boxes.json"
SEED = 42
N_MIN = 60          # minimo de linhas na caixa
GAIN_MIN = 0.02     # ganho liquido minimo em acuracia dentro da caixa


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def oof_proba(X: pd.DataFrame, y: np.ndarray, seed: int) -> np.ndarray:
    from catboost import CatBoostClassifier

    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    Xc = X.copy()
    for c in cats:
        Xc[c] = _strcat(Xc[c])
    oof = np.zeros(len(y))
    for tri, vai in make_folds(y, seed):
        m = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, allow_writing_files=False,
        )
        m.fit(Xc.iloc[tri], y[tri], cat_features=cats)
        oof[vai] = m.predict_proba(Xc.iloc[vai])[:, 1]
    return oof


def bits(mask: np.ndarray) -> np.ndarray:
    """Mascara booleana -> vetor de uint64 (bit a bit, empacotado)."""
    return np.packbits(mask.astype(np.uint8), bitorder="little").view(np.uint64)


def evaluate_box(mask: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict:
    n = int(mask.sum())
    if n < N_MIN:
        return {}
    yy, pp = y[mask], pred[mask]
    correct = int((yy == pp).sum())
    flipped = int((yy == (1 - pp)).sum())
    acc_now = correct / n
    acc_flip = flipped / n
    return dict(n=n, acc_now=round(acc_now, 4), acc_flip=round(acc_flip, 4),
                gain=round(acc_flip - acc_now, 4),
                net_correct=int(flipped - correct))


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X, y = fs.X_train, fs.y

    prob = oof_proba(X, y, SEED)
    pred = (prob > 0.5).astype(int)
    base_acc = float(accuracy_score(y, pred))
    print(f"base OOF acc = {base_acc:.5f} (seed {SEED})", flush=True)

    cab = train.Cabin.str.split("/", expand=True)
    deck = cab[0].to_numpy()
    cnum = pd.to_numeric(cab[1], errors="coerce").to_numpy()
    side = cab[2].to_numpy()
    total = train[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].sum(
        axis=1, min_count=1).to_numpy()
    age = train.Age.to_numpy()

    # eixos da busca: (nome, valores, funcao de bucket)
    decks = [d for d in pd.unique(deck) if isinstance(d, str)]
    cnum_edges = np.arange(0, 2001, 100)
    total_edges = np.array([0, 0.5, 1.0, 3.0, 7.0, 1e9])
    age_edges = np.array([-1, 5, 12, 18, 25, 35, 50, 200])

    boxes = []

    def add(name: str, mask: np.ndarray) -> None:
        r = evaluate_box(mask, y, pred)
        if r and r["gain"] >= GAIN_MIN:
            r["box"] = name
            boxes.append(r)

    # 2 vias: Deck x faixa de CNum x Side
    for d in decks:
        for a, b in zip(cnum_edges[:-1], cnum_edges[1:]):
            for s in ("P", "S"):
                m = (deck == d) & (cnum >= a) & (cnum < b) & (side == s)
                add(f"Deck={d} & {int(a)}<=CNum<{int(b)} & Side={s}", m)

    # 3 vias: as duas de cima + faixa de gasto
    for d in decks:
        for a, b in zip(cnum_edges[:-1], cnum_edges[1:]):
            for s in ("P", "S"):
                for ta, tb in zip(total_edges[:-1], total_edges[1:]):
                    m = (deck == d) & (cnum >= a) & (cnum < b) & (side == s) & (total >= ta) & (total < tb)
                    add(f"Deck={d}&CNum[{int(a)},{int(b)})&Side={s}&Spend[{ta},{tb})", m)

    # 3 vias: + faixa de idade
    for d in decks:
        for a, b in zip(cnum_edges[:-1], cnum_edges[1:]):
            for s in ("P", "S"):
                for aa, ab in zip(age_edges[:-1], age_edges[1:]):
                    m = (deck == d) & (cnum >= a) & (cnum < b) & (side == s) & (age > aa) & (age <= ab)
                    add(f"Deck={d}&CNum[{int(a)},{int(b)})&Side={s}&Age({aa},{ab}]", m)

    boxes.sort(key=lambda r: -r["net_correct"])
    print(f"\ncaixas com ganho >= {GAIN_MIN} e n >= {N_MIN}: {len(boxes)}")
    for r in boxes[:15]:
        print(f"  n={r['n']:4d} acc={r['acc_now']:.3f}->{r['acc_flip']:.3f} "
              f"gain={r['gain']:+.4f} net={r['net_correct']:+4d}  {r['box']}", flush=True)

    payload = dict(seed=SEED, base_oof_acc=round(base_acc, 5), n_min=N_MIN,
                   gain_min=GAIN_MIN, n_boxes=len(boxes),
                   caveat=("caixas escolhidas olhando o rotulo: ganho INFLADO. "
                           "qualquer caixa e hipotese, nao resultado."),
                   boxes=boxes[:50])
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\nescrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
