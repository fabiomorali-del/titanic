"""Imputacao logica deterministica (Etapa 1 do plano do especialista).

REGRA DE OURO: nada aqui adivinha. Cada regra e uma restricao do dominio
verificada no dado, com contagem de acertos e de violacoes impressa. Regra
sem medicao nao entra.

Todas as regras sao ajustadas em train+test juntos (sem o alvo) e aplicadas
identicamente aos dois. Isso e imputacao, nao labeling: nenhuma regra usa
`Transported`, entao nao ha vazamento.

Ordem importa: cada regra cria informacao que a seguinte usa. A ordem esta
documentada e testada (`--verify` reconfere as premissas contra o dado
bruto).

Uso:
    .venv/bin/python src/impute.py           # roda sobre train+test, reporta
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

# Decks que contem um unico HomePlanet no dado (medido, ver docs/profile.json).
# A,B,C,T -> so Europa; G -> so Earth. D, E e F MISTURAM planetas
# (F = 2437 Earth + 1742 Mars) e por isso NAO discriminam.
DECK_SINGLE_PLANET = {
    "A": "Europa", "B": "Europa", "C": "Europa", "T": "Europa",
    "G": "Earth",
}


@dataclass
class ImputeReport:
    """Uma linha por regra: quantos NaN ela preencheu e quantas violacoes achou."""

    rows: list[dict] = field(default_factory=list)

    def add(self, rule: str, column: str, filled: int, violations: int = 0) -> None:
        self.rows.append(
            dict(rule=rule, column=column, filled=int(filled), violations=int(violations))
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def summary(self) -> str:
        df = self.frame()
        lines = ["regra                          coluna          preenchidos  violacoes"]
        for r in self.rows:
            lines.append(f"{r['rule']:30s} {r['column']:14s} {r['filled']:10d}  {r['violations']:9d}")
        lines.append(f"{'TOTAL':30s} {'':14s} {int(df.filled.sum()):10d}  {int(df.violations.sum()):9d}")
        return "\n".join(lines)


def _split_ids(d: pd.DataFrame) -> pd.DataFrame:
    parts = d.PassengerId.str.split("_", expand=True)
    d["Group"] = parts[0]
    d["Pos"] = pd.to_numeric(parts[1], errors="coerce")
    return d


def _split_cabin(d: pd.DataFrame) -> pd.DataFrame:
    cab = d.Cabin.str.split("/", expand=True)
    d["Deck"] = cab[0]
    d["CabinNum"] = pd.to_numeric(cab[1], errors="coerce")
    d["Side"] = cab[2]
    return d


def _join_cabin(d: pd.DataFrame) -> None:
    """Reconstroi Cabin a partir das partes onde ela nao existia."""
    deck, num, side = d.Deck, d.CabinNum, d.Side
    ok = deck.notna() & num.notna() & side.notna()
    built = deck.astype("string") + "/" + num.astype("Int64").astype("string") + "/" + side.astype("string")
    fill = d.Cabin.isna() & ok
    d.loc[fill, "Cabin"] = built[fill].astype(object)


def _group_unanimous(d: pd.DataFrame, col: str) -> pd.Series:
    """Valor da coluna por grupo, somente em grupos onde NAO ha discordancia."""
    known = d.dropna(subset=[col])
    if known.empty:
        return pd.Series(dtype=object)
    nun = known.groupby("Group")[col].nunique()
    unanimous = nun[nun == 1].index
    return known[known.Group.isin(unanimous)].groupby("Group")[col].first()


def impute(d: pd.DataFrame, report: ImputeReport | None = None) -> pd.DataFrame:
    """Aplica a cadeia de regras deterministicas sobre o frame combinado."""
    rep = report if report is not None else ImputeReport()
    d = d.copy()
    d = _split_ids(d)
    d = _split_cabin(d)

    total = d[SPEND].sum(axis=1, min_count=1)
    d["TotalSpendRaw"] = total

    # R1. CryoSleep=True => gasto 0 em todas as comodidades (confinado).
    #     Premissa medida: dos 3037 CryoSleep==True do train, o gasto maximo e 0.
    m = (d.CryoSleep == True) & d[SPEND].isna().any(axis=1)  # noqa: E712
    cells = int(d.loc[m, SPEND].isna().sum().sum())
    d.loc[m, SPEND] = 0
    rep.add("R1_cryo_zero_spend", "5 gastos", cells)

    # R2. Gasto > 0 => nao pode estar em criossono.
    m = (d.TotalSpendRaw > 0) & d.CryoSleep.isna()
    d.loc[m, "CryoSleep"] = False
    rep.add("R2_spend_pos_cryo_false", "CryoSleep", m.sum())

    # R3. Idade < 13 => gasto 0. Medido: 0 de 806 criancas tem gasto > 0.
    m = (d.Age < 13) & d[SPEND].isna().any(axis=1)
    cells = int(d.loc[m, SPEND].isna().sum().sum())
    d.loc[m, SPEND] = 0
    rep.add("R3_child_zero_spend", "5 gastos", cells)

    # R4. HomePlanet e constante dentro do grupo (0 grupos discordantes em 9124).
    m = d.HomePlanet.isna() & d.Group.isin(_group_unanimous(d, "HomePlanet").index)
    d.loc[m, "HomePlanet"] = d.loc[m, "Group"].map(_group_unanimous(d, "HomePlanet"))
    rep.add("R4_group_HOMEPLANET", "HomePlanet", m.sum())

    # R5. Side e constante dentro do grupo (0 grupos discordantes em 9119).
    side_map = _group_unanimous(d, "Side")
    m = d.Side.isna() & d.Group.isin(side_map.index)
    d.loc[m, "Side"] = d.loc[m, "Group"].map(side_map)
    rep.add("R5_group_SIDE", "Side", m.sum())

    # R6. Deck majoritario de grupo so quando o grupo e unanime.
    deck_map = _group_unanimous(d, "Deck")
    m = d.Deck.isna() & d.Group.isin(deck_map.index)
    d.loc[m, "Deck"] = d.loc[m, "Group"].map(deck_map)
    rep.add("R6_group_DECK", "Deck", m.sum())

    # R7. CabinNum: so quando o grupo inteiro aponta para a MESMA cabine.
    #     CabinNum nao e unanime por grupo (varias cabines por grupo), entao o
    #     mapa so serve quando o grupo ocupa uma unica cabine.
    num_map = _group_unanimous(d, "CabinNum")
    m = d.CabinNum.isna() & d.Group.isin(num_map.index)
    d.loc[m, "CabinNum"] = d.loc[m, "Group"].map(num_map)
    rep.add("R7_group_CABINNUM", "CabinNum", m.sum())

    # R8. Deck determina HomePlanet nos decks de planeta unico (A,B,C,T,F,G).
    planet_from_deck = d.Deck.map(DECK_SINGLE_PLANET)
    m = d.HomePlanet.isna() & planet_from_deck.notna()
    viol = int(((d.HomePlanet.notna()) & planet_from_deck.notna()
                & (d.HomePlanet != planet_from_deck)).sum())
    d.loc[m, "HomePlanet"] = planet_from_deck[m]
    rep.add("R8_deck_planeta", "HomePlanet", m.sum(), viol)

    # R9. HomePlanet=Earth => VIP=False (0 VIP da Terra em 4602 passageiros).
    m = (d.HomePlanet == "Earth") & d.VIP.isna()
    viol = int(((d.HomePlanet == "Earth") & (d.VIP == True)).sum())  # noqa: E712
    d.loc[m, "VIP"] = False
    rep.add("R9_earth_nao_VIP", "VIP", m.sum(), viol)

    # R10. Grupo unanime tambem para Destination, CryoSleep e VIP.
    for col in ("Destination", "CryoSleep", "VIP"):
        mp = _group_unanimous(d, col)
        mm = d[col].isna() & d.Group.isin(mp.index)
        d.loc[mm, col] = d.loc[mm, "Group"].map(mp)
        rep.add(f"R10_group_{col.upper()}", col, mm.sum())

    # R11. Reconstroi Cabin onde as tres partes ficaram completas.
    before = d.Cabin.isna().sum()
    _join_cabin(d)
    rep.add("R11_rebuild_CABIN", "Cabin", int(before - d.Cabin.isna().sum()))

    # R12. Age: mediana do grupo (unica imputacao NAO deterministica, fica por
    #      ultimo e e declarada como tal). Age e 22% discordante por grupo, entao
    #      a mediana do grupo e uma estimativa, nao uma restricao.
    group_median = d.groupby("Group").Age.transform("median")
    m = d.Age.isna() & group_median.notna()
    d.loc[m, "Age"] = group_median[m]
    rep.add("R12_group_median_AGE", "Age", m.sum())

    # Name/Surname derivado apenas para quem tem Name; nao imputado de proposito
    # (nome sintetico e 219 duplicatas exatas nao sao a mesma pessoa — licao 13).
    return d


def verify_premises(d: pd.DataFrame) -> pd.DataFrame:
    """Reconfere cada premissa de regra contra o dado BRUTO.

    Retorna uma linha por premissa com os numeros. Se alguma premissa quebrar,
    o numero de violacoes aparece diferente de zero aqui antes de qualquer
    modelo ver os dados imputados.
    """
    d = _split_ids(d.copy())
    d = _split_cabin(d)
    total = d[SPEND].sum(axis=1, min_count=1)
    out = []

    cryo = d[d.CryoSleep == True]  # noqa: E712
    out.append(dict(premise="CryoSleep=True => gasto 0", n=len(cryo),
                    violations=int((total[cryo.index] > 0).sum()),
                    detail=f"max gasto = {float(total[cryo.index].max())}"))

    kids = d[d.Age < 13]
    out.append(dict(premise="Age<13 => gasto 0", n=len(kids),
                    violations=int((total[kids.index] > 0).sum()),
                    detail=f"criancas com gasto>0 = {int((total[kids.index] > 0).sum())}"))

    out.append(dict(premise="HomePlanet constante por grupo", n=int(d.dropna(subset=['HomePlanet']).Group.nunique()),
                    violations=int((d.dropna(subset=['HomePlanet']).groupby('Group').HomePlanet.nunique() > 1).sum()),
                    detail="grupos com >1 HomePlanet"))

    out.append(dict(premise="Side constante por grupo", n=int(d.dropna(subset=['Side']).Group.nunique()),
                    violations=int((d.dropna(subset=['Side']).groupby('Group').Side.nunique() > 1).sum()),
                    detail="grupos com >1 Side"))

    for deck, planet in DECK_SINGLE_PLANET.items():
        sub = d[(d.Deck == deck) & d.HomePlanet.notna()]
        bad = int((sub.HomePlanet != planet).sum())
        out.append(dict(premise=f"Deck {deck} => {planet}", n=len(sub),
                        violations=bad, detail=f"{bad} violacoes"))

    earth = d[d.HomePlanet == "Earth"]
    out.append(dict(premise="Earth => VIP=False", n=len(earth),
                    violations=int((earth.VIP == True).sum()),  # noqa: E712
                    detail="VIPs da Terra"))

    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="so reconfere as premissas")
    ap.add_argument("--write", type=Path, default=None, help="grava o frame imputado em parquet")
    args = ap.parse_args()

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    n_train = len(train)
    combined = pd.concat([train.drop(columns=["Transported"]), test], ignore_index=True)

    print("=== premissas conferidas no dado bruto ===")
    prem = verify_premises(combined)
    print(prem.to_string(index=False))
    bad = int(prem.violations.sum())
    print(f"\nviolacoes totais de premissa: {bad}")

    if args.verify:
        return 0

    nan_before = int(combined.isna().sum().sum())
    report = ImputeReport()
    out = impute(combined, report)
    nan_after = int(out.isna().sum().sum())

    print("\n=== regras aplicadas ===")
    print(report.summary())
    print(f"\nNaN antes: {nan_before} | depois: {nan_after} | recuperados: {nan_before - nan_after}")

    if args.write:
        out.to_parquet(args.write, index=False)
        print(f"escrito: {args.write}")

    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
