"""Testa canais de informacao que a ablacao de 24 grupos nunca tocou.

Hipotese do usuario: o teto e convencao, nao informacao. Teste honesto:
existe sinal nao explorado nos dados brutos? Se sim, o teto sobe de verdade.

Canais testados (todos sem usar rotulo fora da dobra):
  PID    - PassengerId numerico + ordinal dentro do grupo
  NAME   - tokens lexicais de Name (nunca usados como valor, so como grupo)
  BOTH

Baseline = BASELINE_GROUPS (o mesmo que gerou o CV 0.81541).
Teste pareado Nadeau-Bengio, 3 seeds, 5 folds.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path("/media/fabio/NVME Dados/Projetos/titanic")
sys.path.insert(0, str(ROOT / "src"))
from features import BASELINE_GROUPS, build_features  # noqa: E402

DATA = ROOT / "data" / "shared"
SEEDS = [42, 7, 2024]
MDE_R1 = 0.005119
CB = dict(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3.0,
          verbose=0, allow_writing_files=False)


def folds_for(y, seed):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def pid_features(train, test):
    """PassengerId numerico e ordinal dentro do grupo (target-free)."""
    out = []
    for d in (train, test):
        pid = d.PassengerId.astype(str)
        grp = pid.str.split("_").str[0].astype(int)
        ordi = pid.str.split("_").str[1].astype(int)
        out.append(pd.DataFrame({
            "pid_num": grp,
            "pid_ord": ordi,
            "pid_combined": grp * 10 + ordi,
            "pid_is_first": (ordi == 1).astype(int),
        }))
    return out


def name_features(train, test):
    """Tokens lexicais de Name (target-free: so contagem/frequencia)."""
    n = []
    for d in (train, test):
        nm = d.Name.fillna("").astype(str)
        sur = nm.str.split().str[-1]
        fir = nm.str.split().str[0]
        n.append(pd.DataFrame({
            "name_len": nm.str.len(),
            "first_len": fir.str.len(),
            "sur_len": sur.str.len(),
            "sur_freq": sur.map(sur.value_counts()).fillna(0),
            "first_freq": fir.map(fir.value_counts()).fillna(0),
            "name_nwords": nm.str.split().str.len(),
        }))
    return n


def add_block(fs, train, test, which):
    Xtr, Xte = fs.X_train.copy(), fs.X_test.copy()
    blocks = []
    if which in ("PID", "BOTH"):
        a, b = pid_features(train, test)
        Xtr = pd.concat([Xtr, a], axis=1); Xte = pd.concat([Xte, b], axis=1)
        blocks.append("pid")
    if which in ("NAME", "BOTH"):
        a, b = name_features(train, test)
        Xtr = pd.concat([Xtr, a], axis=1); Xte = pd.concat([Xte, b], axis=1)
        blocks.append("name")
    return Xtr, Xte, blocks


def prep(Xtr, Xte):
    Xtr, Xte = Xtr.copy(), Xte.copy()
    cat = []
    for j, c in enumerate(Xtr.columns):
        if str(Xtr[c].dtype) == "category" or Xtr[c].dtype == object:
            cats = pd.Index(sorted(set(Xtr[c].dropna().astype(str))
                                   | set(Xte[c].dropna().astype(str))))
            mp = {v: i for i, v in enumerate(cats)}
            # CatBoost exige int/str em cat_features; NaN vira a string "<NA>"
            Xtr[c] = Xtr[c].astype(str).map(mp).fillna(-1).astype(int).astype(str)
            Xte[c] = Xte[c].astype(str).map(mp).fillna(-1).astype(int).astype(str)
            cat.append(j)
        else:
            Xtr[c] = pd.to_numeric(Xtr[c], errors="coerce")
            Xte[c] = pd.to_numeric(Xte[c], errors="coerce")
    return Xtr, Xte, cat


def run(Xtr, y, cat, seeds):
    """OOF por seed, sempre refitando o encoder dentro da dobra."""
    oof = {}
    for seed in seeds:
        p = np.full(len(y), np.nan)
        for tri, vai in folds_for(y, seed):
            m = CatBoostClassifier(random_seed=seed, cat_features=cat,
                                   thread_count=4, **CB)
            m.fit(Xtr.iloc[tri], y[tri])
            p[vai] = m.predict_proba(Xtr.iloc[vai])[:, 1]
        oof[seed] = p
    return oof


def nb(d, n_tr, n_te):
    n = len(d)
    se = math.sqrt(float(d.var(ddof=1)) * (1.0 / n + n_te / n_tr))
    t = float(d.mean() / se) if se > 0 else 0.0
    return {"mean": float(d.mean()), "se": se, "t": t,
            "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
            "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]}


def main():
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)
    y = np.asarray(fs.y).astype(int).ravel()
    n_tr, n_te = len(y) - len(y) // 5, len(y) // 5

    results = {}
    oofs = {}
    for which in ("BASE", "PID", "NAME", "BOTH"):
        Xtr, Xte, blocks = add_block(fs, train, test, which)
        Xtr, Xte, cat = prep(Xtr, Xte)
        oof = run(Xtr, y, cat, SEEDS)
        accs = {s: float(accuracy_score(y, oof[s] > 0.5)) for s in SEEDS}
        mean_acc = float(np.mean(list(accs.values())))
        results[which] = {"acc_per_seed": accs, "acc_mean": round(mean_acc, 5),
                          "n_features": int(Xtr.shape[1]), "blocks": blocks}
        oofs[which] = oof
        print(f"{which:5s} n_feat={Xtr.shape[1]:3d} acc={mean_acc:.5f} "
              f"{ {s: round(a, 5) for s, a in accs.items()} }", flush=True)

    base = oofs["BASE"]
    for which in ("PID", "NAME", "BOTH"):
        deltas = []
        for s in SEEDS:
            a = accuracy_score(y, base[s] > 0.5)
            b = accuracy_score(y, oofs[which][s] > 0.5)
            deltas.append(b - a)
        t = nb(np.array(deltas), n_tr, n_te)
        results[which]["vs_base"] = t
        verdict = ("entra" if (t["mean"] >= MDE_R1 and t["ci95"][0] > 0)
                   else ("sai" if t["mean"] < 0 else "inconclusivo"))
        results[which]["verdict"] = verdict
        print(f"\n{which} vs BASE: {t['mean']:+.5f} IC95 [{t['ci95'][0]:+.5f},"
              f" {t['ci95'][1]:+.5f}] p={t['p_value']:.4f} -> {verdict}", flush=True)

    # o canal PID merece um teste direto de informacao, nao so de modelo
    corr = pd.Series(pid_features(train, test)[0].pid_combined).corr(
        pd.Series(y.astype(float)))
    results["pid_corr_with_target"] = round(float(corr), 5)
    print(f"\ncorrelacao pid_combined x y: {corr:+.5f}", flush=True)

    (ROOT / "reports" / "canal_novo_probe.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print("\nescrito reports/canal_novo_probe.json")


if __name__ == "__main__":
    main()
