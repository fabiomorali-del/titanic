"""O CV estratificado e otimista por vazamento de grupo? Medido, nao suposto.

A hipotese (levantada pelos especialistas, e plausivel):
StratifiedKFold separa PassageId, nao GroupId. Se membros do mesmo grupo de
viagem compartilham o rotulo alem do que as features explicam, o modelo ve no
treino parte do grupo que vai avaliar, e a CV sai otimista. No test os 3063
grupos sao todos novos, entao esse sinal nao existe la — o que explicaria boa
parte do gap CV 0.81541 vs LB 0.80360.

O doc `CERNE-MATEMATICO.md` ja tocava no assunto, mas comparava CatBoost sob
GroupKFold (0.81721) com LightGBM estratificado (0.80962) numa seed. Modelos
diferentes: a comparacao nao decide nada. Aqui e o mesmo modelo, as mesmas
seeds, e as MESMAS LINHAS — teste pareado por linha (McNemar exato) mais
bootstrap do delta.

Protocolo:
  - CatBoost identico ao baseline (600 iters, lr .05, depth 6, l2 3)
  - StratifiedKFold(5, seed)      -> OOF do cache `reports/error_agreement.npz`
  - GroupKFold(5, seed, shuffle)  -> OOF calculado aqui, sobre GroupId
  - delta = acc_group - acc_strat, IC95 por bootstrap de linhas (10k)
  - McNemar exato sobre os discordantes (b = strat certo/group errado,
    c = strat errado/group certo)

Leitura:
  - delta negativo e 3/3 seeds  -> o CV estratificado era otimista; corrigir o
    baseline documentado e reavaliar o gap contra o LB sem chamar de misterio.
  - delta ~ 0                   -> nao ha vazamento de grupo; o gap e ruido.

Uso: .venv/bin/python src/groupkfold_probe.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold

from features import BASELINE_GROUPS, build_features

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
NPZ = ROOT / "reports" / "error_agreement.npz"
OUT = ROOT / "reports" / "groupkfold_probe.json"
SEEDS = [42, 7, 2024]
TAU = 0.5
N_BOOT = 10000


def _strcat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "nan").astype(str)


def oof_catboost(X: pd.DataFrame, y: np.ndarray, folds, seed: int) -> np.ndarray:
    from catboost import CatBoostClassifier

    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    Xc = X.copy()
    for c in cats:
        Xc[c] = _strcat(Xc[c])
    oof = np.zeros(len(y))
    for tri, vai in folds:
        m = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, allow_writing_files=False,
        )
        m.fit(Xc.iloc[tri], y[tri], cat_features=cats)
        oof[vai] = m.predict_proba(Xc.iloc[vai])[:, 1]
    return oof


def main() -> int:
    z = np.load(NPZ)
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    X, y = fs.X_train, fs.y
    groups = train.PassengerId.str.split("_").str[0].astype(int).to_numpy()

    payload: dict = {"seeds": SEEDS, "tau": TAU, "n_groups_train": int(len(np.unique(groups))),
                     "n_groups_test": int(test.PassengerId.str.split("_").str[0].nunique()),
                     "per_seed": []}
    rng = np.random.default_rng(0)

    for seed in SEEDS:
        gkf = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(gkf.split(X, y, groups=groups))
        p_group = oof_catboost(X, y, folds, seed)
        p_strat = z[f"s{seed}_catboost"]

        c_s = (p_strat > TAU).astype(int) == y
        c_g = (p_group > TAU).astype(int) == y
        b = int((c_s & ~c_g).sum())          # estratificado certo, grupo errado
        c = int((~c_s & c_g).sum())          # estratificado errado, grupo certo
        n = len(y)
        delta = float(c_g.mean() - c_s.mean())

        idx = rng.integers(0, n, size=(N_BOOT, n))
        boots = c_g[idx].mean(axis=1) - c_s[idx].mean(axis=1)
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

        p_mcnemar = 1.0 if b + c == 0 else float(
            stats.binomtest(min(b, c), b + c, 0.5).pvalue)

        row = dict(
            seed=seed,
            acc_stratified=round(float(c_s.mean()), 5),
            acc_group=round(float(c_g.mean()), 5),
            delta=round(delta, 5),
            ci95=[round(ci[0], 5), round(ci[1], 5)],
            discordantes=dict(strat_certo_group_errado=b, strat_errado_group_certo=c),
            mcnemar_p=round(p_mcnemar, 4),
            fold_sizes_group=[int(len(v)) for _, v in folds],
        )
        payload["per_seed"].append(row)
        OUT.write_text(json.dumps(payload, indent=1) + "\n")
        print(f"seed {seed}: strat {row['acc_stratified']:.5f} -> group "
              f"{row['acc_group']:.5f}  delta {delta:+.5f} "
              f"CI95 [{ci[0]:+.5f},{ci[1]:+.5f}]  McNemar p={p_mcnemar:.4g} "
              f"(b={b}, c={c})", flush=True)

    d = [r["delta"] for r in payload["per_seed"]]
    mean_d = float(np.mean(d))
    leak = mean_d < 0 and all(x < 0 for x in d)
    # A leitura e derivada do veredito, nunca hardcoded: um texto fixo que
    # afirma "delta negativo nas 3 seeds" contradiz o dado quando 2 deltas
    # sao positivos (licao 29 - veredito sempre gerado pelo codigo).
    reading = (
        f"delta negativo nas {len(d)}/{len(d)} seeds = StratifiedKFold inflava a CV; "
        "o baseline honesto e o de GroupKFold e o modelo deve ser selecionado nele."
        if leak else
        f"delta nao negativo em todas as seeds ({[round(x, 5) for x in d]}), media "
        f"{mean_d:+.5f}: nao ha evidencia de vazamento de grupo; o gap CV-LB e ruido."
    )
    payload["summary"] = dict(
        mean_delta=round(mean_d, 5),
        deltas_per_seed=[round(x, 5) for x in d],
        acc_group_mean=round(float(np.mean([r["acc_group"] for r in payload["per_seed"]])), 5),
        acc_strat_mean=round(float(np.mean([r["acc_stratified"] for r in payload["per_seed"]])), 5),
        verdict=("vazamento_de_grupo" if leak else "sem_vazamento"),
        reading=reading,
    )
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"\n=== AGREGADO ===")
    print(f"delta medio (group - strat): {mean_d:+.5f}  por seed {d}")
    print(f"acc strat media {payload['summary']['acc_strat_mean']:.5f} | "
          f"acc group media {payload['summary']['acc_group_mean']:.5f}")
    print(f"veredito: {payload['summary']['verdict']}")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
