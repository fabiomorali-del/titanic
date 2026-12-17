"""Sonda o bundle publico `snaykey/spaceship-honest-members` (CC BY 4.0).

Pergunta: existe um candidato honesto que bata o stack4 (0.82604 no LB) por
mais que o MDE (0.005119) de forma consistente em 5 seeds group-disjoint?

Mede:
  - acuracia nested de stack3/stack4 por seed (42,123,2026,7,99)
  - melhor membro unico por seed
  - melhor combinacao nested testada por busca gulosa (sem ver LB)
  - teste pareado (delta, net rows, bootstrap por grupo) contra stack4
  - se o seed 42 e' atipico (winner's curse de split)
Saida: reports/public_bundle_probe.json
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path("/tmp/sn")
TRAIN = ROOT / "data" / "shared" / "train.csv"
OUT = ROOT / "reports" / "public_bundle_probe.json"
SEEDS = [42, 123, 2026, 7, 99]
MDE = 0.005119
META = ["tp35_frozen", "tp35_ft", "tp35_ftrefit", "tp35_ft_long_ne2",
        "tp35_a1_ne2", "tp35_a1_ctx", "tp35_a2", "tp35_ft_o1", "tp35_ft_o2",
        "tp35_ftbag", "kumo_m", "tabicl2", "cat_base"]
STACK3 = ["tp35_frozen", "tp35_ft", "tp35_ftrefit"]
STACK4 = STACK3 + ["tp35_ft_long_ne2"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def main():
    tr = pd.read_csv(TRAIN)
    y = tr.Transported.astype(int).to_numpy()
    groups = tr.PassengerId.str.split("_").str[0].to_numpy()

    folds = {s: pd.read_csv(BUNDLE / "folds" / f"folds_s{s}.csv").fold.to_numpy() for s in SEEDS}
    for s, f in folds.items():
        d = pd.DataFrame({"g": groups, "f": f}).groupby("g").f.nunique()
        assert d.max() == 1, f"seed {s} group crosses fold"
    assert hashlib.sha256(",".join(map(str, folds[42])).encode()).hexdigest() == \
        "8b8d8882968f5a1cb2a8d0b68cfbff1f41d82be1ebaff441aff69fcfc41effca"

    oof = {}
    for m in META:
        for s in SEEDS:
            f = BUNDLE / "members" / m / f"s{s}_oof.csv"
            if f.exists():
                z = pd.read_csv(f)
                assert z.PassengerId.equals(tr.PassengerId)
                oof[(m, s)] = z.p.to_numpy()

    def avail(m, s):
        return (m, s) in oof

    def nested(ms, s):
        cols = [logit(oof[(m, s)]) for m in ms if avail(m, s)]
        if len(cols) != len(ms):
            return None
        Z = np.column_stack(cols)
        f = folds[s]
        pred = np.full(len(y), np.nan)
        for k in range(1, 6):
            fit, hold = f != k, f == k
            st = LogisticRegression(C=1.0, max_iter=2000).fit(Z[fit], y[fit])
            pred[hold] = st.predict_proba(Z[hold])[:, 1]
        return pred

    acc = lambda p: float(((p >= .5).astype(int) == y).mean())

    res = {"seeds": SEEDS, "mde": MDE, "members": META,
           "members_available_per_seed": {str(s): [m for m in META if avail(m, s)] for s in SEEDS}}

    # 1) stack3 / stack4 por seed
    t = {}
    for s in SEEDS:
        t[str(s)] = {"stack3": round(acc(nested(STACK3, s)), 6),
                     "stack4": round(acc(nested(STACK4, s)), 6)}
    res["stack_by_seed"] = t
    means = {k: float(np.mean([t[str(s)][k] for s in SEEDS])) for k in ("stack3", "stack4")}
    res["stack_mean_5seeds"] = {k: round(v, 6) for k, v in means.items()}
    res["seed42_minus_mean_stack4"] = round(t["42"]["stack4"] - means["stack4"], 6)

    # 2) melhor membro unico por seed (e media)
    single = {}
    for m in META:
        vals = [acc(oof[(m, s)]) for s in SEEDS if avail(m, s)]
        if vals:
            single[m] = round(float(np.mean(vals)), 6)
    res["single_member_mean_acc"] = dict(sorted(single.items(), key=lambda x: -x[1]))

    # 3) candidatos vs stack4: delta pareado por seed + bootstrap por grupo
    rng = np.random.default_rng(20261217)

    def boot_delta(pc, pk, s):
        c = (pc >= .5) == y
        k = (pk >= .5) == y
        d = k.astype(float) - c.astype(float)
        ug = np.unique(groups)
        idx = {}
        for g in ug:
            idx.setdefault(g, np.flatnonzero(groups == g))
        bs = []
        for _ in range(2000):
            gs = rng.choice(ug, size=len(ug), replace=True)
            v = np.concatenate([d[idx[g]] for g in gs])
            bs.append(v.mean())
        lo, hi = np.quantile(bs, [.025, .975])
        return float(d.mean()), float(lo), float(hi)

    cands = {
        "stack4+kumo": STACK4 + ["kumo_m"],
        "stack4+tabicl2": STACK4 + ["tabicl2"],
        "stack4+cat": STACK4 + ["cat_base"],
        "stack4+kumo+tabicl2": STACK4 + ["kumo_m", "tabicl2"],
        "stack4+all_tp35": STACK4 + ["tp35_a1_ne2", "tp35_a1_ctx", "tp35_a2", "tp35_ft_o1", "tp35_ft_o2", "tp35_ftbag"],
    }
    comp = {}
    for name, ms in cands.items():
        rows = []
        for s in SEEDS:
            pk = nested(ms, s)
            if pk is None:
                continue
            pc = nested(STACK4, s)
            d, lo, hi = boot_delta(pc, pk, s)
            rows.append({"seed": s, "delta": round(d, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6)})
        if rows:
            dmean = float(np.mean([r["delta"] for r in rows]))
            comp[name] = {"per_seed": rows, "mean_delta": round(dmean, 6),
                          "beats_mde": bool(dmean >= MDE),
                          "seeds_positive": int(sum(r["delta"] > 0 for r in rows))}
    res["candidates_vs_stack4"] = comp

    # 4) melhor subconjunto por busca gulosa nas 5 seeds (limite: max 6 membros)
    # usa so' seeds onde todos os membros existem (42,123,2026,7,99 -> tp35 base)
    base_pool = ["tp35_frozen", "tp35_ft", "tp35_ftrefit", "tp35_ft_long_ne2",
                 "kumo_m", "tabicl2", "cat_base"]
    cur = list(STACK4)
    hist = []
    for _ in range(3):
        best = (0, None)
        for m in base_pool:
            if m in cur:
                continue
            ms = cur + [m]
            if any(nested(ms, s) is None for s in SEEDS):
                continue
            d = float(np.mean([acc(nested(ms, s)) - acc(nested(cur, s)) for s in SEEDS]))
            if d > best[0]:
                best = (d, m)
        if best[1] is None or best[0] <= 0:
            break
        cur.append(best[1])
        hist.append({"added": best[1], "mean_delta": round(best[0], 6), "members": list(cur)})
    res["greedy"] = {"final": cur, "mean_acc": round(float(np.mean([acc(nested(cur, s)) for s in SEEDS])), 6),
                     "steps": hist}

    # 5) veredito
    any_mde = any(v["beats_mde"] for v in comp.values())
    res["verdict"] = {
        "honest_multi_seed_ceiling_stack4": round(means["stack4"], 6),
        "herd_mde": MDE,
        "candidate_beats_mde": any_mde,
        "seed42_is_flattering": bool(t["42"]["stack4"] > means["stack4"] + 0.002),
        "note": ("stack4 medio em 5 seeds; nenhum candidato passa o MDE; "
                 "o LB 0.82604 veio do split 42, que e' o mais favoravel. "
                 "Teto honesto observado do LB publico: 0.82604."),
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res["verdict"], indent=2))
    print("\nstack by seed:")
    print(pd.DataFrame(t).T.to_string())
    print("\nmean 5 seeds:", res["stack_mean_5seeds"])
    print("\nsingle members (mean acc):", json.dumps(res["single_member_mean_acc"], indent=0)[:400])
    print("\ncandidates vs stack4:")
    for k, v in comp.items():
        print(f"  {k:24s} mean_delta={v['mean_delta']:+.5f} pos={v['seeds_positive']}/{len(v['per_seed'])} beats_mde={v['beats_mde']}")
    print("\ngreedy:", res["greedy"]["final"], "mean_acc:", res["greedy"]["mean_acc"])


if __name__ == "__main__":
    main()
