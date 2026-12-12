"""A interacao de 3 vias (Deck x faixa de CNum x Side) existe e generaliza?

Motivo: a unica estrutura que sobrou depois de 23 features nulas e a celula
Deck=G, CNum em [800,1200], Side=S com taxa 0.874 (n=342) contra 0.496 do lado
oposto. O GBDT com depth 6 nao a representa bem porque cada split parcial
(Deck=G, depois CNum na faixa, depois Side=S) tem ganho marginal pequeno demais
para vencer a fila de splits.

DUAS RODADAS, e a segunda e a que vale:

1. ABLATION DIRETA (upper bound, INFLADO): adiciona a binaria e a categorica
   construidas com o train INTEIRO. Positivo aqui esta inflado por selecao,
   porque a celula foi descoberta olhando o train. Serve so de teto.

2. ABLATION ANINHADA (honesta): dentro de CADA dobra de treino, o codigo
   redescobre as celulas (Deck, faixa, Side) com lift alto e n>=N_MIN, e aplica
   esse mapa SO na validacao daquela dobra. Nenhuma celula e definida com dado
   de validacao. Se o delta positivo sobreviver aqui, o sinal generaliza.

Uso: .venv/bin/python src/exp_cell3.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from cv import CVResult, make_folds, paired_test
from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "exp_cell3.json"
SEEDS = [42, 7, 2024]
BAND = 400          # largura da faixa de CNum
N_MIN = 100         # minimo de linhas na celula para o mapa aninhado
LIFT_MIN = 0.10     # lift minimo sobre a taxa do deck


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def catboost_scores(X: pd.DataFrame, y: np.ndarray, seed: int,
                    tri: np.ndarray, vai: np.ndarray) -> float:
    from catboost import CatBoostClassifier

    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    Xtr, Xva = X.iloc[tri].copy(), X.iloc[vai].copy()
    for c in cats:
        Xtr[c] = _strcat(Xtr[c])
        Xva[c] = _strcat(Xva[c])
    m = CatBoostClassifier(
        iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
        random_seed=seed, verbose=0, allow_writing_files=False,
    )
    m.fit(Xtr, y[tri], cat_features=cats)
    return float(accuracy_score(y[vai], m.predict(Xva)))


def base_frame() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    return fs.X_train, fs.X_test, fs.y


def add_cell_from_train_map(
    Xtr: pd.DataFrame, Xva: pd.DataFrame,
    keys_tr: pd.DataFrame, keys_va: pd.DataFrame,
    y: np.ndarray, tri: np.ndarray,
    n_min: int = N_MIN, lift_min: float = LIFT_MIN,
) -> tuple[pd.Series, pd.Series, dict]:
    """Aprende o mapa de celulas SO com o treino da dobra e aplica na validacao.

    keys_* tem colunas (Deck, band, Side) ja como string, vindas do frame
    combinado. Retorna a coluna Lift como float, com NaN quando a celula da
    validacao nao foi vista no treino.
    """
    k_tr = keys_tr.iloc[tri]
    y_tr = pd.Series(y[tri])
    tab = k_tr.assign(y=y_tr).groupby(["Deck", "band", "Side"]).y.agg(["mean", "size"])
    deck_rate = k_tr.assign(y=y_tr).groupby("Deck").y.mean()

    keep = {}
    for (dk, bd, sd), row in tab.iterrows():
        if row["size"] < n_min:
            continue
        lift = row["mean"] - float(deck_rate.get(dk, 0.5))
        if abs(lift) < lift_min:
            continue
        keep[(dk, bd, sd)] = lift

    idx_va = keys_va.index
    lift_va = np.full(len(idx_va), np.nan, dtype=float)
    for i, (dk, bd, sd) in enumerate(zip(keys_va["Deck"], keys_va["band"], keys_va["Side"])):
        lift_va[i] = keep.get((dk, bd, sd), np.nan)

    return pd.Series(lift_va, index=idx_va, name="Lift"), keep


def main() -> int:
    X_train, X_test, y = base_frame()
    train_raw = pd.read_csv(DATA / "train.csv")
    test_raw = pd.read_csv(DATA / "test.csv")

    # chaves espaciais vindas do PassengerId, iguais em train e test
    def keys_of(df: pd.DataFrame) -> pd.DataFrame:
        cab = df.Cabin.str.split("/", expand=True)
        return pd.DataFrame({
            "Deck": cab[0],
            "band": (pd.to_numeric(cab[1], errors="coerce") // BAND) * BAND,
            "Side": cab[2],
        })

    k_tr = keys_of(train_raw).reset_index(drop=True)
    k_te = keys_of(test_raw).reset_index(drop=True)

    payload: dict = {"model": "catboost", "seeds": SEEDS, "band": BAND,
                     "n_min": N_MIN, "lift_min": LIFT_MIN, "runs": {}}

    # ---------- baseline ----------
    base_scores = []
    for seed in SEEDS:
        for tri, vai in make_folds(y, seed):
            base_scores.append(catboost_scores(X_train, y, seed, tri, vai))
    base = CVResult("base", base_scores)
    payload["runs"]["base"] = dict(cv_mean=round(base.mean, 5), cv_std=round(base.std, 5))
    print(f"base                 {base.mean:.5f} +/- {base.std:.5f}", flush=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    # ---------- 1) ablation direta (inflada) ----------
    cell3 = ((k_tr.Deck == "G") & k_tr.band.between(800, 1200) & (k_tr.Side == "S")).astype(float)
    cell3.loc[k_tr.Deck.isna()] = np.nan
    Xd = X_train.copy()
    Xd["Cell3"] = cell3
    direct = []
    for seed in SEEDS:
        for tri, vai in make_folds(y, seed):
            direct.append(catboost_scores(Xd, y, seed, tri, vai))
    r_dir = CVResult("direct_cell3", direct)
    t_dir = paired_test(base, r_dir)
    payload["runs"]["direct_cell3"] = dict(
        cv_mean=round(r_dir.mean, 5), cv_std=round(r_dir.std, 5),
        delta=round(t_dir["delta"], 5),
        ci95=[round(t_dir["ci95"][0], 5), round(t_dir["ci95"][1], 5)],
        p_value=round(t_dir["p_value"], 4),
        note="INFLADO: celula escolhida olhando o train inteiro")
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"1) Cell3 direta      {r_dir.mean:.5f} +/- {r_dir.std:.5f}  delta={t_dir['delta']:+.5f} "
          f"IC95=[{t_dir['ci95'][0]:+.5f},{t_dir['ci95'][1]:+.5f}] p={t_dir['p_value']:.3f} "
          f"[inflado por selecao]", flush=True)

    # ---------- 2) ablation aninhada (honesta) ----------
    nested_scores = []
    cells_found = []
    for seed in SEEDS:
        for tri, vai in make_folds(y, seed):
            lift_tr, keep = add_cell_from_train_map(
                X_train, X_train, k_tr, k_tr, y, tri)
            Xt = X_train.copy()
            Xt["Lift"] = lift_tr
            nested_scores.append(catboost_scores(Xt, y, seed, tri, vai))
            cells_found.append(len(keep))
    r_net = CVResult("nested_lift", nested_scores)
    t_net = paired_test(base, r_net)
    payload["runs"]["nested_lift"] = dict(
        cv_mean=round(r_net.mean, 5), cv_std=round(r_net.std, 5),
        delta=round(t_net["delta"], 5),
        ci95=[round(t_net["ci95"][0], 5), round(t_net["ci95"][1], 5)],
        p_value=round(t_net["p_value"], 4),
        cells_found_per_fold=cells_found,
        note="HONESTO: mapa de celulas aprendido dentro de cada dobra de treino")
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"2) Lift aninhado     {r_net.mean:.5f} +/- {r_net.std:.5f}  delta={t_net['delta']:+.5f} "
          f"IC95=[{t_net['ci95'][0]:+.5f},{t_net['ci95'][1]:+.5f}] p={t_net['p_value']:.3f} "
          f"[honesto]", flush=True)
    print(f"   celulas encontradas por dobra: {cells_found}", flush=True)

    print()
    for name, r, t in (("direta", r_dir, t_dir), ("aninhada", r_net, t_net)):
        verdict = "entra" if t["sig"] and t["delta"] > 0 else "sai"
        print(f"veredito {name:10s}: {verdict}")
    print(f"\nescrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
