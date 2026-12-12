"""Ruido de rotulo e dependencia intra-grupo — so com train, sem tocar no LB.

Responde, com numero e IC, o que o brief deixou como "teto vs ruido":

1. CONCORDANCIA INTRA-GRUPO. Se membros do mesmo GroupId compartilham destino
   alem do que as features explicam, existe dependencia residual que nenhuma
   feature plana captura (24 grupos de features ja deram nulo) e que o
   StratifiedKFold pode estar inflando. Baseline: os mesmos rotulos permutados
   200 vezes, mesma estatistica. Sem excesso sobre a permutacao, nao ha o que
   explorar por grupo — e o gap CV-LB nao vem de vazamento intra-grupo.

2. PARES QUASE-DUPLICADOS. Chave exata nas categoricas + tolerancia em Age,
   TotalSpend e CabNum. Conta pares, conflitos (rotulos diferentes) e IC Wilson.
   Isto estima inconsistencia local rotulo-vs-x; nao e o erro de Bayes.

3. ESTABILIDADE EM METADES DISJUNTAS POR GRUPO. Treina em A, prediz B e
   vice-versa, mesmos hiperparametros. Casos em que AMBOS os modelos, treinados
   sem ver um ao outro, estao confiantes e errados = piso de inconsistencia
   rotulo-vs-modelo (nao prova de Bayes, mas e lower bound honesto).

4. SUPERFICIE DO DECODIFICADOR GRUPO-CONSISTENTE. Casos OOF com p em [0.40,0.60]
   que pertencem a grupos onde >=2 companheiros tem p>0.80 na mesma classe.
   Se a contagem for ~0, a regra nao tem onde atuar e o caminho b2 morre por
   ausencia de massa, nao por falta de tentativa.

Uso:
    .venv/bin/python src/noise_probe.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from features import BASELINE_GROUPS, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
REPORT = ROOT / "reports" / "noise_probe.json"
N_PERM = 200


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (float((c - h) / d), float((c + h) / d))


def pair_agreement(labels: np.ndarray, groups: np.ndarray) -> tuple[float, int]:
    """Fracao de pares do mesmo grupo com mesmo rotulo, ponderada por par."""
    df = pd.DataFrame({"y": labels, "g": groups})
    same = tot = 0
    for _, v in df.groupby("g").y:
        n = len(v)
        if n < 2:
            continue
        pos = int(v.sum())
        same += pos * (pos - 1) // 2 + (n - pos) * (n - pos - 1) // 2
        tot += n * (n - 1) // 2
    return (same / tot if tot else float("nan"), tot)


def near_duplicate_conflicts(df: pd.DataFrame) -> dict:
    """Pares quase-duplicados: categoricas iguais, numericas dentro de tolerancia."""
    key_cols = ["HomePlanet", "Destination", "CryoSleep", "VIP", "Deck", "Side"]
    work = df.copy()
    for c in key_cols:
        work[c] = work[c].astype(object).where(work[c].notna(), "nan").astype(str)
    work["_key"] = work[key_cols].agg("|".join, axis=1)

    pairs = conflicts = 0
    for _, g in work.groupby("_key"):
        if len(g) < 2:
            continue
        age = g["Age"].to_numpy()
        spend = g["_total"].to_numpy()
        cab = g["_cabnum"].to_numpy()
        y = g["Transported"].to_numpy()
        n = len(g)
        for i in range(n):
            for j in range(i + 1, n):
                if not (np.isnan(age[i]) and np.isnan(age[j])) and abs(np.nan_to_num(age[i], nan=-99) - np.nan_to_num(age[j], nan=-99)) > 1.0:
                    continue
                if abs(spend[i] - spend[j]) > 0.005 * max(1.0, spend[i], spend[j]):
                    continue
                if abs(cab[i] - cab[j]) > 0:
                    continue
                pairs += 1
                conflicts += int(y[i] != y[j])
    lo, hi = wilson(conflicts, pairs)
    return dict(pairs=int(pairs), conflicts=int(conflicts),
                rate=round(conflicts / pairs, 4) if pairs else None,
                ci95=[round(lo, 4), round(hi, 4)] if pairs else None)


def halves_stability(fs, seeds: list[int]) -> dict:
    return dict(per_seed=[_halves_one(fs, s) for s in seeds])


def _halves_one(fs, seed: int) -> dict:
    from catboost import CatBoostClassifier

    df = fs.X_train
    gid = getattr(fs, "groups", None)
    if gid is None or len(gid) != len(df):
        raise SystemExit("grupos ausentes/incompativeis: atribuir GroupId em fs.groups")
    gid = np.asarray(gid)
    uniq = np.unique(gid)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    set_b = set(uniq[: len(uniq) // 2])
    m_b = np.array([g in set_b for g in gid])
    m_a = ~m_b

    cats = [c for c in df.columns if str(df[c].dtype) == "category"]
    X = df.copy()
    for c in cats:
        X[c] = X[c].astype(object).where(X[c].notna(), "nan").astype(str)
    y = fs.y

    def fit_predict(idx_tr, idx_te):
        m = CatBoostClassifier(iterations=600, learning_rate=0.05, depth=6,
                               l2_leaf_reg=3.0, random_seed=seed, verbose=0,
                               allow_writing_files=False)
        m.fit(X.iloc[idx_tr], y[idx_tr], cat_features=cats)
        return m.predict_proba(X.iloc[idx_te])[:, 1]

    ia, ib = np.where(m_a)[0], np.where(m_b)[0]
    p = np.full(len(y), np.nan)
    p[ib] = fit_predict(ia, ib)
    p[ia] = fit_predict(ib, ia)

    pred = (p > 0.5).astype(int)
    conf = np.abs(p - 0.5) > 0.4          # p<=0.10 ou p>=0.90
    wrong = pred != y
    conf_wrong = conf & wrong
    n_conf = int(conf.sum())
    lo, hi = wilson(int(conf_wrong.sum()), n_conf)
    acc = float((pred == y).mean())
    return dict(seed=seed, acc=round(acc, 5),
                n_confident=n_conf,
                n_conf_wrong=int(conf_wrong.sum()),
                rate_conf_wrong=round(float(conf_wrong.sum()) / n_conf, 4),
                ci95=[round(lo, 4), round(hi, 4)])


def group_decoder_surface(oof: dict, groups: np.ndarray, y: np.ndarray) -> dict:
    """Casos ambiguos cujo grupo tem companheiros confiantes na mesma classe."""
    p = oof["p"]
    gid = np.asarray(groups)
    amb = (p >= 0.40) & (p <= 0.60)
    res = {"n_ambiguous": int(amb.sum())}
    df = pd.DataFrame({"p": p, "g": gid, "y": y, "amb": amb})
    hits = []
    for g, sub in df.groupby("g"):
        if len(sub) < 2 or not sub.amb.any():
            continue
        conf_hi = (sub.p > 0.80).sum()
        conf_lo = (sub.p < 0.20).sum()
        for _, row in sub[sub.amb].iterrows():
            others_hi = conf_hi - int(row.p > 0.80)
            others_lo = conf_lo - int(row.p < 0.20)
            if others_hi >= 2 or others_lo >= 2:
                hits.append(dict(g=str(g), p=float(row.p), y=int(row.y),
                                 others_hi=int(others_hi), others_lo=int(others_lo)))
    res["n_ambiguous_in_confident_group"] = len(hits)
    if hits:
        h = pd.DataFrame(hits)
        # se a maioria do grupo acerta o ambiguo, a regra tem o que ganhar
        maj = np.where(h.others_hi >= h.others_lo, 1, 0)
        res["majority_would_be_right"] = int((maj == h.y).sum())
        res["n_hits"] = int(len(h))
    return res


def main() -> int:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    fs = build_features(train, test, BASELINE_GROUPS)

    gid = np.asarray(train.PassengerId.str.split("_").str[0])
    y = train.Transported.astype(int).to_numpy()

    # --- 1. concordancia intra-grupo vs permutacao
    obs, n_pairs = pair_agreement(y, gid)
    rng = np.random.default_rng(0)
    perm = np.array([pair_agreement(rng.permutation(y), gid)[0] for _ in range(N_PERM)])
    p_emp = float((perm >= obs).mean())
    sec1 = dict(observed=round(obs, 4), pairs=int(n_pairs),
                perm_mean=round(float(perm.mean()), 4),
                perm_ci95=[round(float(np.percentile(perm, 2.5)), 4),
                           round(float(np.percentile(perm, 97.5)), 4)],
                excess=round(obs - float(perm.mean()), 4),
                p_one_sided=p_emp)

    # --- 2. quase-duplicados
    nd = train.copy()
    nd["_total"] = nd[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].sum(axis=1)
    c = nd.Cabin.str.split("/", expand=True)
    nd["Deck"], nd["_cabnum"] = c[0], pd.to_numeric(c[1], errors="coerce")
    nd["Side"] = c[2]
    nd["_cabnum"] = nd["_cabnum"].fillna(-1)
    sec2 = near_duplicate_conflicts(nd)

    # --- 3. metades disjuntas por grupo
    fs2 = build_features(train, test, BASELINE_GROUPS)
    fs2.groups = gid
    sec3 = halves_stability(fs2, [42, 7, 2024])

    # --- 4. superficie do decodificador de grupo (OOF em cache)
    sec4 = None
    cache = ROOT / "reports" / "error_agreement.npz"
    if cache.exists():
        z = np.load(cache)
        key = "s42_catboost"
        if key in z.files:
            sec4 = group_decoder_surface({"p": z[key]}, gid, y)

    # --- vereditos derivados dos numeros, nao escritos a mao
    dec = sec2["ci95"] or [0, 1]
    v_dup = ("inconclusivo (n<200)" if sec2["pairs"] < 200
             else "conflito alto" if dec[0] > 0.10 else "conflito baixo")
    v_grp = ("dependencia real e nao explicada" if sec1["p_one_sided"] < 0.01 and sec1["excess"] > 0.02
             else "dependencia de grupo indistinguivel de ruido")
    gd = sec4 or {}
    n_hits = gd.get("n_hits") or 0
    right = gd.get("majority_would_be_right") or 0
    v_dec = (None if not gd else
             "sem superficie" if n_hits < 30 else
             "regra da maioria erra mais do que acerta (refutada)" if right * 2 < n_hits else
             "superficie pequena, maioria acertaria mais -> testar nested")

    payload = dict(
        intra_group_agreement=sec1,
        near_duplicates=sec2,
        halves_stability=sec3,
        group_decoder=sec4,
        verdicts=dict(intra_group=v_grp, near_duplicates=v_dup, group_decoder=v_dec),
        reading=dict(
            intra_group=("excesso sobre a permutacao mede dependencia de rotulo intra-grupo. "
                         "Excesso grande NAO implica vazamento do Stratified: se as features ja "
                         "carregam o que o grupo compartilha (cabine, deck, CryoSleep, gasto), o "
                         "GroupKFold nao muda nada — foi o medido (-0.00046). As duas medidas so "
                         "fazem sentido lidas juntas."),
            near_dup=("conflito entre quase-duplicados e inconsistencia local rotulo-vs-x, nao erro "
                      "de Bayes; com n<200 o IC de Clopper-Pearson manda e o ponto nao vale"),
            halves=("confiante-e-errado nos DOIS sentidos = piso de inconsistencia rotulo-vs-modelo; "
                    "nao e teto, e lower bound do que nenhum modelo fixa"),
            group_decoder=("mede a superficie do caminho 'decodificacao grupo-consistente'. Se a "
                           "maioria do grupo erra na maioria dos casos ambiguos, a regra nao tem "
                           "como pagar o proprio custo; nao precisa de teste nested para ser refutada"),
        ),
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=1) + "\n")

    print(f"1. intra-grupo: obs {sec1['observed']} vs perm {sec1['perm_mean']} "
          f"IC {sec1['perm_ci95']} excesso {sec1['excess']:+.4f} p={sec1['p_one_sided']:.3f} "
          f"({sec1['pairs']} pares)")
    print(f"2. quase-duplicados: {sec2['conflicts']}/{sec2['pairs']} conflitos "
          f"= {sec2['rate']} IC {sec2['ci95']}")
    for r in sec3["per_seed"]:
        print(f"3. metades seed {r['seed']}: acc {r['acc']} | confiantes {r['n_confident']} | "
              f"confiante-e-errado {r['n_conf_wrong']} ({r['rate_conf_wrong']}) IC {r['ci95']}")
    if sec4:
        print(f"4. decodificador: ambiguos {sec4['n_ambiguous']} | em grupo confiante "
              f"{sec4['n_ambiguous_in_confident_group']} | maioria acertaria "
              f"{sec4.get('majority_would_be_right')}")
    print(f"escrito: {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
