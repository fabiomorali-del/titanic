"""Diagnostico interno da celula G x 800-1200 x Side S (fecha o negativo por medicao).

`src/exp_cell3.py` mostrou que a binaria da celula NAO ganha CV:
  direta   delta -0.00192  p=0.078
  aninhada delta -0.00169  p=0.223

Um p-valor nao significativo nao e fechamento: pode esconder um efeito que existe
e o modelo ja absorve, ou um efeito que nao transfere. Este script registra o que
o parecer externo exigiu para distinguir os dois, com OUT-OF-FOLD:

  - n da celula (in e out of fold)
  - acuracia DENTRO da celula, base vs base+Cell3
  - G+ (acertos ganhos: FN->TP e FP->TN) e G- (acertos perdidos: TN->FP e TP->FN)
  - G+ - G-, que e o efeito liquido em acertos DENTRO da celula e tem que bater
    com (tp+tn) da matriz, senao a contabilidade esta errada
  - predicao media dentro da celula e no LADO OPOSTO (G_800_1200_P), para
    verificar se a feature move o lado errado junto
  - quantos casos mudam de classe ao adicionar a feature

Se G+ - G- ~ 0 e a predicao media nao muda, o GBDT JA representava a celula:
o negativo e por absorcao, nao por falta de representacao.
Se G+ > 0 com G- > 0, a feature troca acertos por acertos e o CV nao ve.

Uso: .venv/bin/python src/diagnose_cell3.py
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
OUT = ROOT / "reports" / "diagnose_cell3.json"
SEEDS = [42, 7, 2024]


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def oof_predict(X: pd.DataFrame, y: np.ndarray, seed: int) -> np.ndarray:
    """Probabilidade out-of-fold (a linha i nunca foi vista pelo modelo que a prediz)."""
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


def cell_stats(y: np.ndarray, prob: np.ndarray, mask: np.ndarray) -> dict:
    pred = (prob > 0.5).astype(int)
    yy, pp = y[mask], pred[mask]
    tp = int(((pp == 1) & (yy == 1)).sum())
    fn = int(((pp == 0) & (yy == 1)).sum())
    fp = int(((pp == 1) & (yy == 0)).sum())
    tn = int(((pp == 0) & (yy == 0)).sum())
    return dict(
        n=int(mask.sum()), tp=tp, fn=fn, fp=fp, tn=tn,
        accuracy=round(float((tp + tn) / max(len(yy), 1)), 5),
        prob_mean=round(float(prob[mask].mean()), 5),
        true_rate=round(float(yy.mean()), 5),
    )


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X_base, y = fs.X_train, fs.y

    cab = train.Cabin.str.split("/", expand=True)
    deck = cab[0]
    cnum = pd.to_numeric(cab[1], errors="coerce")
    side = cab[2]

    in_cell = ((deck == "G") & cnum.between(800, 1200) & (side == "S")).to_numpy()
    opp_cell = ((deck == "G") & cnum.between(800, 1200) & (side == "P")).to_numpy()

    X_with = X_base.copy()
    cell_dummy = ((deck == "G") & cnum.between(800, 1200) & (side == "S")).astype(float)
    cell_dummy.loc[deck.isna()] = np.nan
    X_with["Cell3"] = cell_dummy

    payload: dict = {"seeds": SEEDS, "n_train": len(y),
                     "cell_definition": "Deck==G & 800<=CNum<=1200 & Side==S",
                     "cell_n_train": int(in_cell.sum()),
                     "opposite_side_n_train": int(opp_cell.sum()),
                     "per_seed": []}

    for seed in SEEDS:
        pb = oof_predict(X_base, y, seed)
        pw = oof_predict(X_with, y, seed)
        row = dict(
            seed=seed,
            base=cell_stats(y, pb, in_cell),
            with_cell3=cell_stats(y, pw, in_cell),
            opposite_base=cell_stats(y, pb, opp_cell),
            opposite_with_cell3=cell_stats(y, pw, opp_cell),
            global_acc_base=round(float(accuracy_score(y, (pb > 0.5).astype(int))), 5),
            global_acc_with=round(float(accuracy_score(y, (pw > 0.5).astype(int))), 5),
        )
        # Transicoes 2x2 completas dentro da celula. Ganho: FN->TP ou FP->TN.
        # Perda: TN->FP ou TP->FN. A soma tem que fechar com a matriz 2x2,
        # senao a contabilidade esta errada (licao 23).
        b_pred = (pb > 0.5).astype(int)
        w_pred = (pw > 0.5).astype(int)
        changed = (b_pred != w_pred) & in_cell
        yv = y == 1
        t = dict(
            fn_to_tp=int((changed & (b_pred == 0) & yv).sum()),
            fp_to_tn=int((changed & (b_pred == 1) & ~yv).sum()),
            tn_to_fp=int((changed & (b_pred == 0) & ~yv).sum()),
            tp_to_fn=int((changed & (b_pred == 1) & yv).sum()),
        )
        g_plus = t["fn_to_tp"] + t["fp_to_tn"]
        g_minus = t["tn_to_fp"] + t["tp_to_fn"]
        row["transitions"] = t
        row["G_plus"] = g_plus
        row["G_minus"] = g_minus
        row["G_net"] = g_plus - g_minus
        # conferencia: G_net tem que ser igual ao delta de (tp+tn) na celula
        d_correct = ((row["with_cell3"]["tp"] + row["with_cell3"]["tn"])
                     - (row["base"]["tp"] + row["base"]["tn"]))
        assert d_correct == row["G_net"], (d_correct, row["G_net"], t)
        row["n_class_changed_in_cell"] = int(changed.sum())
        row["n_class_changed_total"] = int((b_pred != w_pred).sum())
        payload["per_seed"].append(row)
        OUT.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"seed {seed}: base acc={row['base']['accuracy']:.4f} "
              f"with acc={row['with_cell3']['accuracy']:.4f} "
              f"G+={g_plus} G-={g_minus} net={g_plus - g_minus:+d} "
              f"| prob_media {row['base']['prob_mean']:.4f} -> "
              f"{row['with_cell3']['prob_mean']:.4f}", flush=True)

    # agregado
    agg_gp = sum(r["G_plus"] for r in payload["per_seed"])
    agg_gm = sum(r["G_minus"] for r in payload["per_seed"])
    base_acc = float(np.mean([r["base"]["accuracy"] for r in payload["per_seed"]]))
    with_acc = float(np.mean([r["with_cell3"]["accuracy"] for r in payload["per_seed"]]))
    chg = [r["n_class_changed_in_cell"] for r in payload["per_seed"]]

    payload["summary"] = dict(
        cell_accuracy_base=round(base_acc, 5),
        cell_accuracy_with_cell3=round(with_acc, 5),
        G_plus=agg_gp, G_minus=agg_gm, G_net=agg_gp - agg_gm,
        class_changes_in_cell_per_seed=chg,
        reading=(
            "se G_net~0 e as mudancas de classe sao poucas, o GBDT ja representava "
            "a celula e a binaria e redundante"
        ),
    )
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"\n=== AGREGADO (3 seeds) ===")
    print(f"acuracia dentro da celula: base {base_acc:.5f} -> +Cell3 {with_acc:.5f}"
          f"  (delta {with_acc - base_acc:+.5f})")
    print(f"G+ = {agg_gp}  G- = {agg_gm}  G+ - G- = {agg_gp - agg_gm:+d}")
    print(f"casos que mudam de classe dentro da celula por seed: {chg}")
    dg = [round(r["global_acc_with"] - r["global_acc_base"], 5) for r in payload["per_seed"]]
    print(f"delta de acuracia GLOBAL por seed: {dg}  media {np.mean(dg):+.5f}")
    print(f"casos que mudam de classe no dataset inteiro por seed: "
          f"{[r['n_class_changed_total'] for r in payload['per_seed']]}")
    print(f"\nescrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
