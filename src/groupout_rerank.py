"""Re-ranking honesto: quao bem cada candidato publico se comporta quando a
avaliacao e' feita em linhas SEM irmao de grupo (group-out completo)?

Motivo: o OOF do stack4 usa StratifiedGroupKFold, mas os membros do TabPFN
foram treinados com features transdutivas (GroupSize/SurnameSize contam
train+test). Se algum sinal de grupo vazar, o OOF infla de forma desigual entre
candidatos. Aqui medimos a acuracia de cada candidato restrita as linhas cujo
grupo tem tamanho 1 -- onde nenhum vazamento de irmao e' possivel -- e vemos se
a ORDEM dos candidatos muda.

Saida: reports/groupout_rerank.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path("/tmp/sn")
OUT = ROOT / "reports" / "groupout_rerank.json"


def main():
    tr = pd.read_csv(ROOT / "data/shared/train.csv")
    y = tr.Transported.astype(int).to_numpy()
    g = tr.PassengerId.str.split("_").str[0]
    size = g.map(g.value_counts())
    single = (size == 1).to_numpy()
    multi = ~single
    print(f"n={len(y)}  singleton={single.sum()}  multi={multi.sum()}")

    seeds = [42, 123, 2026, 7, 99]
    rows = []
    # public bundle members
    for d in sorted((BUNDLE / "members").iterdir()):
        name = d.name
        for s in seeds:
            f = d / f"s{s}_oof.csv"
            if not f.exists():
                continue
            p = pd.read_csv(f).p.to_numpy()
            rows.append(dict(cand=name, seed=s,
                             all=float(((p >= .5) == y).mean()),
                             single=float(((p[single] >= .5) == y[single]).mean()),
                             multi=float(((p[multi] >= .5) == y[multi]).mean())))
    # our own models
    ours = {
        "OURS_nest4": ROOT / "colab_job/colab_runs/kaggle-ft-submit-nest4/outputs/oof.npz",
        "OURS_stack4pub": ROOT / "colab_job/colab_runs/public-stack4-ccby4/outputs/oof.npz",
    }
    for name, f in ours.items():
        z = np.load(f, allow_pickle=True)
        k = [x for x in z.keys() if x != "y"][0]
        p = np.asarray(z[k]).ravel()
        rows.append(dict(cand=name, seed=42,
                         all=float(((p >= .5) == y).mean()),
                         single=float(((p[single] >= .5) == y[single]).mean()),
                         multi=float(((p[multi] >= .5) == y[multi]).mean())))
    df = pd.DataFrame(rows)
    # aggregate by candidate: mean over available seeds
    agg = df.groupby("cand").agg(n_seeds=("seed", "size"),
                                 all=("all", "mean"),
                                 single=("single", "mean"),
                                 multi=("multi", "mean")).reset_index()
    agg["gap_multi_minus_single"] = agg["multi"] - agg["single"]
    agg = agg.sort_values("single", ascending=False)

    print("\n=== mean over seeds: full OOF vs singleton-only (leakage-free) ===")
    print(agg.round(5).to_string(index=False))

    # rank correlation between 'all' ranking and 'single' ranking
    from scipy.stats import spearmanr
    r_all, p_all = spearmanr(agg["all"], agg["single"])
    print(f"\nspearman(all-rank, single-rank) = {r_all:+.4f}  p={p_all:.4f}")

    # per-seed for the key comparison
    key = df[df.cand.isin(["tp35_ft_long_ne2", "kumo_m", "tabicl2", "cat_base", "tp35_frozen"])]
    print("\n=== per-seed, the stack4 members vs challengers ===")
    print(key.pivot_table(index="cand", columns="seed", values="single").round(4).to_string())

    res = {
        "n_singleton": int(single.sum()),
        "n_multi": int(multi.sum()),
        "aggregate": agg.round(6).to_dict(orient="records"),
        "spearman_all_vs_single": round(float(r_all), 4),
        "p_value": round(float(p_all), 4),
        "interpretation": (
            "A ordem dos candidatos em linhas singleton (sem irmao possivel) e' "
            "comparada com a ordem no OOF completo. Se a ordem muda, o OOF "
            "completo estava ordenando por vazamento de grupo, nao por qualidade."
        ),
    }
    OUT.write_text(json.dumps(res, indent=2))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
