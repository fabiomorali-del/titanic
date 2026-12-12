"""Analise de colisao de features: diagnostico EXPLORATORIO, nao piso de Bayes.

O objetivo original era estimar quanto do erro e ruido de rotulo. Depois de dois
pareceres externos, o escopo foi corrigido: este script mede a taxa de desacordo
entre linhas que compartilham a mesma chave, e so isso. Ele NAO estima o erro
irredutivel, por tres motivos registrados:

1. O denominador e condicional as linhas colidentes. No nivel bruto sao 3 de 35
   linhas (0.0857); como fracao do dataset seria 3/8693 = 0.00035. Nao e
   comparavel ao erro OOF sobre 8693 linhas.
2. O nivel bruto tem 17 grupos e 35 linhas: Wilson95 de 0.0857 e [0.030, 0.224],
   largo o bastante para conter o erro do modelo (0.181). A estimativa nao tem
   precisao para decidir nada.
3. A chave usada nao e o vetor x completo (nao inclui Name, Group, Cabin).

O que o script serve: mostrar a direcao do efeito. O desacordo cai de 0.220
(grosso) para 0.086 (bruto), e ~894 das 911 colisoes do nivel fino sao espurias
(o agrupamento grosso junta linhas que nao sao identicas). Sem uma estimativa
fora da amostra, a queda nao prova folga recuperavel.

Se precisar de um piso de Bayes de verdade, o caminho e aprendizado com rotulos
ruidosos (ex.: confident learning / Northcutt et al.), nao colisao in-sample.

Uso: .venv/bin/python src/collision_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "collision_analysis.json"

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def prepare() -> pd.DataFrame:
    tr = pd.read_csv(DATA / "train.csv")
    d = tr.copy()
    cab = d.Cabin.str.split("/", expand=True)
    d["Deck"] = cab[0]
    d["CNum"] = pd.to_numeric(cab[1], errors="coerce")
    d["Side"] = cab[2]
    d["Group"] = d.PassengerId.str.split("_").str[0]
    d["Total"] = d[SPEND].sum(axis=1, min_count=1)
    d["y"] = d.Transported.astype(int)
    return d


def grain_frame(d: pd.DataFrame, level: str) -> tuple[pd.DataFrame, list[str]]:
    """Frame de chaves por granularidade, do mais grosso ao mais fino."""
    g = pd.DataFrame(index=d.index)
    g["y"] = d["y"]
    if level == "gross":
        g["age_b"] = (d.Age // 20).astype("Int64")
        g["tot_b"] = np.log1p(d.Total).floordiv(1).astype("Int64")
        g["cab_b"] = (d.CNum // 500).astype("Int64")
        cols = ["HomePlanet", "CryoSleep", "Destination", "Deck", "Side", "VIP", "age_b", "tot_b", "cab_b"]
    elif level == "medium":
        g["age_b"] = (d.Age // 10).astype("Int64")
        g["tot_b"] = (np.log1p(d.Total) * 2).round().astype("Int64")
        g["cab_b"] = (d.CNum // 200).astype("Int64")
        cols = ["HomePlanet", "CryoSleep", "Destination", "Deck", "Side", "VIP", "age_b", "tot_b", "cab_b"]
    elif level == "fine":
        g["age_b"] = (d.Age // 5).astype("Int64")
        g["tot_b"] = np.log1p(d.Total).round(1)
        g["cab_b"] = (d.CNum // 50).astype("Int64")
        cols = ["HomePlanet", "CryoSleep", "Destination", "Deck", "Side", "VIP", "age_b", "tot_b", "cab_b"]
    elif level == "raw":
        cols = ["HomePlanet", "CryoSleep", "Destination", "Deck", "Side", "VIP", "Age", "Total"] + SPEND + ["CNum"]
    else:
        raise ValueError(level)
    for c in cols:
        if c not in g.columns:
            g[c] = d[c].reset_index(drop=True)
    return g, cols


def measure(d: pd.DataFrame, level: str) -> dict:
    g, key = grain_frame(d, level)
    n_used = int(g.dropna().shape[0])

    grp = g.groupby(key, dropna=False).y.agg(["mean", "size"])
    multi = grp[grp["size"] > 1]
    collisions = int(len(multi))
    rows_in_collision = int(multi["size"].sum())

    if collisions == 0:
        return dict(level=level, n_used=n_used, groups=len(grp), collisions=0,
                    rows_in_collision=0, disagreement=0.0, disagreement_n=0)

    # Desacordo: quantas linhas colidentes discordam da maioria do proprio grupo.
    disagree = float(multi.apply(lambda r: min(r["mean"], 1 - r["mean"]) * r["size"], axis=1).sum())
    return dict(
        level=level, n_used=n_used, groups=int(len(grp)), collisions=collisions,
        rows_in_collision=rows_in_collision,
        disagreement=round(disagree / rows_in_collision, 5),
        disagreement_n=int(round(disagree)),
    )


def main() -> int:
    d = prepare()
    rows = [measure(d, lv) for lv in ("gross", "medium", "fine", "raw")]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    print("\nleitura: 'disagreement' e a taxa de desacordo DENTRO das linhas colidentes.")
    print("A queda com o afinamento mostra direcao, nao quantifica folga.")
    print("\nATENCAO: 'disagreement' e condicional as linhas colidentes.")
    print("Nao comparar com o erro OOF (0.181 sobre 8693 linhas): denominadores diferentes.")
    print("O nivel bruto tem 35 linhas -> Wilson95 [0.030, 0.224], largo demais para decidir.")

    OUT.write_text(json.dumps(dict(rows=rows,
        caveat="desacordo condicional as linhas colidentes; NAO e piso de Bayes"), indent=1) + "\n")
    print(f"escrito: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
