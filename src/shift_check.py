"""O test difere do train? Validacao adversarial + marginais com correcao.

Hipoteses a testar (levantadas pelos especialistas):
  (1) o test tem distribuicao diferente do train, o que derruba o LB sem nada
      estar "errado" no modelo;
  (2) o test tem menos massa na regiao facil (Deck G / 800-1200 / Side S).

Metodo:
  - adversarial validation: LGBM treinado a separar train (0) de test (1) com
    as MESMAS features do modelo. AUC 0.50 = indistinguiveis; AUC > 0.55 com IC
    excluindo 0.50 = shift detectavel. AUC por bloco de features diz ONDE.
  - marginais: qui-quadrado para categoricas, KS para numericas, correcao de
    Holm para o numero de testes.
  - proporcao da celula G/800-1200/S no train e no test, com Wilson 95%.

Interpretacao: adversarial AUC so mede separabilidade marginal/conjunta das
features — nao prova que o rotulo condicional mudou. Mas se AUC ~0.50, a
hipotese de shift perde a base e o gap CV-LB fica sendo ruido amostral.

Uso: .venv/bin/python src/shift_check.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from features import BASELINE_GROUPS, build_features


def proportion_confint(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% sem dependencia de statsmodels."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "shift_check.json"
SEED = 42
BLOCKS = {
    "cabin": ["Deck", "Side", "CabNum", "CabinCount"],
    "planet_dest": ["HomePlanet", "Destination"],
    "cryo_vip": ["CryoSleep", "VIP"],
    "age": ["Age"],
    "spend": ["log_RoomService", "log_FoodCourt", "log_ShoppingMall", "log_Spa",
              "log_VRDeck", "TotalSpend"],
    "pos": ["Pos"],
}


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def adversarial_auc(X: pd.DataFrame, is_test: np.ndarray, cols: list[str] | None = None) -> dict:
    import lightgbm as lgb

    use = cols if cols else list(X.columns)
    Xc = X[use].copy()
    for c in Xc.columns:
        if str(Xc[c].dtype) == "category":
            Xc[c] = _strcat(Xc[c]).astype("category")
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(is_test))
    for tri, vai in skf.split(Xc, is_test):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                               random_state=SEED, verbose=-1)
        m.fit(Xc.iloc[tri], is_test[tri])
        oof[vai] = m.predict_proba(Xc.iloc[vai])[:, 1]
    auc = float(roc_auc_score(is_test, oof))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(is_test), len(is_test))
        if len(np.unique(is_test[idx])) < 2:
            continue
        boots.append(roc_auc_score(is_test[idx], oof[idx]))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return {"auc": round(auc, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)],
            "n_features": len(use)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, prev = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k] = round(adj, 6)
        prev = adj
    return out


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X = pd.concat([fs.X_train, fs.X_test], ignore_index=True)
    is_test = np.r_[np.zeros(len(train), int), np.ones(len(test), int)]

    payload: dict = {"seed": SEED, "n_train": len(train), "n_test": len(test)}

    payload["adversarial"] = adversarial_auc(X, is_test)
    payload["adversarial_blocks"] = {}
    for name, cols in BLOCKS.items():
        cols = [c for c in cols if c in X.columns]
        if cols:
            payload["adversarial_blocks"][name] = adversarial_auc(X, is_test, cols)
        print(f"bloco {name:12s}: AUC {payload['adversarial_blocks'][name]['auc']:.4f} "
              f"CI {payload['adversarial_blocks'][name]['ci95']}", flush=True)

    # marginais
    pv: dict[str, float] = {}
    for c in ["HomePlanet", "Destination", "Deck", "Side"]:
        ct = pd.crosstab(X[c].astype(str), is_test)
        if ct.shape[0] > 1 and ct.shape[1] == 2:
            pv[f"chi2_{c}"] = float(stats.chi2_contingency(ct)[1])
    for c in ["Age", "CabNum", "TotalSpend", "CabinCount", "Pos"]:
        a = X[c][is_test == 0].dropna()
        b = X[c][is_test == 1].dropna()
        pv[f"ks_{c}"] = float(stats.ks_2samp(a, b).pvalue)
    # tamanho de grupo inferido por split do PassengerId
    gtr = train.PassengerId.str.split("_").str[0]
    gte = test.PassengerId.str.split("_").str[0]
    gs_tr = gtr.map(gtr.value_counts()).to_numpy()
    gs_te = gte.map(gte.value_counts()).to_numpy()
    pv["ks_group_size"] = float(stats.ks_2samp(gs_tr, gs_te).pvalue)
    pv["chi2_cryosleep"] = float(stats.chi2_contingency(
        pd.crosstab(X["CryoSleep"].astype(str), is_test))[1])
    payload["marginals_raw"] = {k: round(v, 6) for k, v in pv.items()}
    payload["marginals_holm"] = holm(pv)

    # celula G/800-1200/S
    def cell(df: pd.DataFrame) -> np.ndarray:
        cab = df.Cabin.str.split("/", expand=True)
        return ((cab[0] == "G") & pd.to_numeric(cab[1], errors="coerce").between(800, 1200)
                & (cab[2] == "S")).to_numpy()

    ctr, cte = cell(train), cell(test)
    lo_tr, hi_tr = proportion_confint(int(ctr.sum()), len(ctr))
    lo_te, hi_te = proportion_confint(int(cte.sum()), len(cte))
    payload["cell_G_800_1200_S"] = dict(
        train=dict(n=int(ctr.sum()), p=round(float(ctr.mean()), 4),
                   wilson=[round(float(lo_tr), 4), round(float(hi_tr), 4)]),
        test=dict(n=int(cte.sum()), p=round(float(cte.mean()), 4),
                  wilson=[round(float(lo_te), 4), round(float(hi_te), 4)]),
        chi2_p=round(float(stats.chi2_contingency(
            pd.crosstab(np.r_[ctr, cte], is_test))[1]), 6),
    )

    auc = payload["adversarial"]["auc"]
    lo = payload["adversarial"]["ci95"][0]
    payload["summary"] = dict(
        adversarial_auc=auc,
        verdict=("shift_detectavel" if lo > 0.55
                 else "diferenca_detectavel_porem_pequena" if lo > 0.50
                 else "sem_shift"),
        reading=("AUC ~0.50 = indistinguiveis. Com n=12970 o teste tem poder para "
                 "detectar diferenca de <1pp, entao AUC 0.54 com IC excluindo 0.50 "
                 "significa 'detectavel, nao material' — confirme olhando as marginais "
                 "(Holm) e a proporcao da celula, nao o AUC sozinho."),
    )
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"\nadversarial global: AUC {auc:.4f} CI {payload['adversarial']['ci95']}")
    print(f"marginais com Holm (p<0.05 = diferente): "
          f"{[k for k, v in payload['marginals_holm'].items() if v < 0.05] or 'nenhuma'}")
    print(f"celula G/800-1200/S: train {ctr.mean():.4f} (n={ctr.sum()}) | "
          f"test {cte.mean():.4f} (n={cte.sum()}) | chi2 p={payload['cell_G_800_1200_S']['chi2_p']}")
    print(f"veredito: {payload['summary']['verdict']}")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
