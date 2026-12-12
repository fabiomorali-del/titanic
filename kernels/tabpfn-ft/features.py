"""Feature engineering unico, aplicado igual em train e test.

Toda feature nova entra por GRUPO nomeado, para que a ablation (reports/ablation.csv)
possa ligar/desligar um grupo e medir o delta em CV.

Regras respeitadas (docs/DOSSIE-COMPETICAO.md):
- as 5 colunas de gasto originais permanecem, alem dos agregados (regra 4);
- deck nao vira ordinal: fica categorico (regra 5);
- nenhum outlier e removido e nenhum NaN e imputado por mediana global
  sem medicao (regra 6) — a imputacao por grupo e um grupo opcional medido.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CATEGORICAL = ["HomePlanet", "Destination", "Deck", "Side", "Sector", "Sector200"]

# Ordem canonica dos grupos. O baseline documentado (0.80962) e:
#   BASE + SPEND_LOG + TOTAL + CABIN_NUM + CABIN_COUNT + POS
FEATURE_GROUPS = [
    "BASE",          # HomePlanet, CryoSleep, Deck, Destination, Age, VIP, Side
    "SPEND_LOG",     # log1p das 5 colunas originais de gasto
    "TOTAL",         # TotalSpend (log1p)
    "SPEND_SPLIT",   # Service (RoomService+Spa+VRDeck) x Consumption (FoodCourt+ShoppingMall)
    "NO_SPEND",      # indicador de gasto total zero
    "CABIN_NUM",     # numero da cabine
    "CABIN_COUNT",   # quantas pessoas na mesma cabine
    "CABIN_REGION",  # bloco de 300 do numero da cabine
    "GROUP_SIZE",    # tamanho do grupo de viagem
    "SOLO",          # viaja sozinho
    "POS",           # posicao dentro do grupo (gggg_pp)
    "IMPUTE_GROUP",  # HomePlanet/Destination/CryoSleep/VIP por grupo
    "DECK_SAFE",     # indicador binario de deck seguro
    "SURNAME",       # tamanho de familia pelo sobrenome
    "MISSING_FLAGS", # flags de ausencia por coluna critica
    # --- grupos espaciais (medidos: taxa do alvo varia por faixa de cabine) ---
    "SECTOR",        # (Deck, CNum//100) como categoria — a celula fisica da nave
    "SECTOR_200",    # (Deck, CNum//200) — versao mais grosseira, menos celulas
    "DECK_PCT",      # posicao relativa da cabine dentro do deck (0..1)
    "ANOM_BAND",     # faixa 800..1200 do deck G (taxa 0.63-0.75 vs 0.42 no resto)
    # --- grupos relativos ao proprio grupo (ver src/exp_group_rel.py) ---
    "GRP_SPEND_SHARE",  # gasto pessoal / gasto do grupo
    "GRP_AGE",          # desvio da idade contra a mediana do grupo + e a crianca?
    "CABIN_OCC",        # ocupacao da cabine (distinta de GroupSize)
    "CABIN_SPREAD",     # quantas cabines distintas o grupo ocupa (cisao familia-cabina)
    "AGE_GROUP",        # idade imputada pela mediana do grupo + flag "era ausente"
]

BASELINE_GROUPS = [
    "BASE", "SPEND_LOG", "TOTAL", "CABIN_NUM", "CABIN_COUNT", "POS",
]


@dataclass
class FeatureSet:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y: np.ndarray
    groups: list[str] = field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        return list(self.X_train.columns)


def _split_ids(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    parts = d.PassengerId.str.split("_", expand=True)
    d["Group"] = parts[0].astype(int)
    d["Pos"] = parts[1].astype(int)
    return d


def _split_cabin(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    cab = d.Cabin.str.split("/", expand=True)
    d["Deck"] = cab[0]
    d["CabNum"] = pd.to_numeric(cab[1], errors="coerce")
    d["Side"] = cab[2]
    return d


def build_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    groups: list[str] | None = None,
) -> FeatureSet:
    """Constroi features para train e test numa passada.

    `groups` seleciona quais grupos entram. Default = BASELINE_GROUPS.
    """
    active = list(BASELINE_GROUPS if groups is None else groups)
    unknown = set(active) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"grupos desconhecidos: {sorted(unknown)}")

    y = train.Transported.astype(int).to_numpy()
    n_train = len(train)
    combined = pd.concat(
        [train.drop(columns=["Transported"]), test], ignore_index=True
    )
    d = _split_ids(combined)
    d = _split_cabin(d)

    # Tudo que depende de agregacao usa apenas o proprio dado (groupby), nunca o alvo.
    counts = d.Group.map(d.Group.value_counts())
    d["GroupSize"] = counts
    d["Solo"] = (counts == 1).astype(int)
    if "CABIN_COUNT" in active:
        d["CabinCount"] = d.groupby("Cabin").PassengerId.transform("count")
    if "CABIN_REGION" in active:
        d["CabinRegion"] = (d.CabNum // 300).astype("float")
        d.loc[d.CabNum.isna(), "CabinRegion"] = np.nan

    total = d[SPEND].sum(axis=1, min_count=1)
    d["TotalSpend"] = np.log1p(total)
    d["NoSpend"] = (total == 0).astype(float)
    d.loc[total.isna(), "NoSpend"] = np.nan
    for c in SPEND:
        d[f"log_{c}"] = np.log1p(d[c])
    service = d[["RoomService", "Spa", "VRDeck"]].sum(axis=1, min_count=1)
    consumption = d[["FoodCourt", "ShoppingMall"]].sum(axis=1, min_count=1)
    d["log_Service"] = np.log1p(service)
    d["log_Consumption"] = np.log1p(consumption)

    if "SECTOR" in active:
        # Celula fisica da nave: deck + centena do numero da cabine.
        # Medido: taxa do alvo oscila de 0.30 (F/300) a 0.75 (G/900).
        sector = d.Deck.astype("string") + "_" + (d.CabNum // 100).astype("Int64").astype("string")
        d["Sector"] = sector.astype(object).where(d.Deck.notna() & d.CabNum.notna(), np.nan).astype("category")
    if "SECTOR_200" in active:
        sector2 = d.Deck.astype("string") + "_" + (d.CabNum // 200).astype("Int64").astype("string")
        d["Sector200"] = sector2.astype(object).where(d.Deck.notna() & d.CabNum.notna(), np.nan).astype("category")
    if "DECK_PCT" in active:
        # Posicao relativa da cabine no seu deck: remove a escala absoluta do
        # numero e deixa o modelo ver "perto da proa/do meio/da popa".
        def _pct(s: pd.Series) -> pd.Series:
            lo, hi = s.min(), s.max()
            if pd.isna(lo) or pd.isna(hi) or hi == lo:
                return s * np.nan
            return (s - lo) / (hi - lo)
        d["DeckPct"] = d.groupby("Deck")["CabNum"].transform(_pct)
    if "ANOM_BAND" in active:
        # Faixa contigua do deck G com taxa muito acima do resto (0.63-0.75 vs 0.42).
        d["AnomBand"] = ((d.Deck == "G") & d.CabNum.between(800, 1200)).astype(float)
        d.loc[d.Deck.isna() | d.CabNum.isna(), "AnomBand"] = np.nan

    if "GRP_SPEND_SHARE" in active:
        # Gasto pessoal sobre o gasto do grupo, e gasto per capita do grupo.
        # Captura o "dependente com gasto zero cuja familia gasta" — sinal que
        # GroupSize/Solo nao veem.
        grp_total = d.groupby("Group")[SPEND].transform("sum").sum(axis=1, min_count=1)
        d["SpendShare"] = (d[SPEND].sum(axis=1, min_count=1) / (grp_total + 1)).fillna(0)
        d["GrpSpendPC"] = np.log1p(grp_total / d["GroupSize"].replace(0, np.nan))

    if "GRP_AGE" in active:
        # Idade relativa ao grupo: crianca entre adultos e multigeracional.
        med = d.groupby("Group")["Age"].transform("median")
        d["AgeVsGroup"] = d["Age"] - med
        d["IsGroupChild"] = (d["Age"] < med - 10).astype(float)
        d.loc[d["Age"].isna() | med.isna(), "IsGroupChild"] = np.nan
        spread = d.groupby("Group")["Age"].transform(lambda s: s.max() - s.min())
        d["GrpAgeSpread"] = spread

    if "CABIN_OCC" in active:
        # Ocupacao da cabine. Distinta de GroupSize: um grupo pode ocupar
        # varias cabines e uma cabine pode misturar grupos.
        occ = d.groupby("Cabin").PassengerId.transform("count")
        d["CabinOcc"] = occ.where(d.Cabin.notna(), np.nan)

    if "CABIN_SPREAD" in active:
        # Cisao familia-cabina: quantas cabines DISTINTAS o grupo ocupa.
        # Medida no dado: a fracao de cabines ocupadas cai de 1.0 (solo)
        # para 0.17-0.25 em grupos de 5-8 — a coerencia intra-grupo so
        # vale quando o grupo compartilha espaco fisico; com a familia
        # espalhada em cabines/lados, o sinal de bloco quebra.
        spread = d.groupby("Group")["Cabin"].transform(
            lambda s: s.dropna().nunique()
        )
        d["CabinSpread"] = spread.astype(float)
        d["CabinSpreadFrac"] = (spread / d["GroupSize"].replace(0, np.nan)).astype(float)

    if "AGE_GROUP" in active:
        # Idade imputada pela mediana do grupo. Medido no dado: 270 NaN de Age
        # (2.08%), dos quais 126 (46.7%) tem alguem com idade no grupo; o erro
        # |Age - mediana(grupo)| nos conhecidos e 0.00 na mediana e 4.50 no p75.
        # A ausencia e MNAR e agrupada (familia viaja junto), entao a mediana
        # global apaga sinal. Flag preserva o "era ausente" para o modelo.
        med = pd.Series(
            np.asarray(d.groupby("Group")["Age"].transform("median"), dtype=float),
            index=d.index,
        )
        d["AgeWasMissing"] = d["Age"].isna().astype(float)
        d["AgeGroupMedian"] = d["Age"].fillna(med)

    if "IMPUTE_GROUP" in active:
        for col in ["HomePlanet", "Destination", "CryoSleep", "VIP"]:
            mode = d.groupby("Group")[col].transform(
                lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan
            )
            d[col] = d[col].fillna(mode)

    if "DECK_SAFE" in active:
        # Decks com taxa acima da media (B, C, G, A) = "seguros".
        d["DeckSafe"] = d.Deck.isin(["A", "B", "C", "G"]).astype(float)
        d.loc[d.Deck.isna(), "DeckSafe"] = np.nan

    if "SURNAME" in active:
        surname = d.Name.str.split().str[-1]
        fam = surname.map(surname.value_counts())
        fam = fam.where(fam <= 100)
        d["FamilySize"] = fam

    cols: list[str] = []
    if "BASE" in active:
        cols += ["HomePlanet", "CryoSleep", "Deck", "Destination", "Age", "VIP", "Side"]
    if "SPEND_LOG" in active:
        cols += [f"log_{c}" for c in SPEND]
    if "TOTAL" in active:
        cols += ["TotalSpend"]
    if "SPEND_SPLIT" in active:
        cols += ["log_Service", "log_Consumption"]
    if "NO_SPEND" in active:
        cols += ["NoSpend"]
    if "CABIN_NUM" in active:
        cols += ["CabNum"]
    if "CABIN_COUNT" in active:
        cols += ["CabinCount"]
    if "CABIN_REGION" in active:
        cols += ["CabinRegion"]
    if "GROUP_SIZE" in active:
        cols += ["GroupSize"]
    if "SOLO" in active:
        cols += ["Solo"]
    if "POS" in active:
        cols += ["Pos"]
    if "DECK_SAFE" in active:
        cols += ["DeckSafe"]
    if "SECTOR" in active:
        cols += ["Sector"]
    if "SECTOR_200" in active:
        cols += ["Sector200"]
    if "DECK_PCT" in active:
        cols += ["DeckPct"]
    if "ANOM_BAND" in active:
        cols += ["AnomBand"]
    if "GRP_SPEND_SHARE" in active:
        cols += ["SpendShare", "GrpSpendPC"]
    if "GRP_AGE" in active:
        cols += ["AgeVsGroup", "IsGroupChild", "GrpAgeSpread"]
    if "CABIN_OCC" in active:
        cols += ["CabinOcc"]
    if "CABIN_SPREAD" in active:
        cols += ["CabinSpread", "CabinSpreadFrac"]
    if "AGE_GROUP" in active:
        cols += ["AgeGroupMedian", "AgeWasMissing"]
    if "SURNAME" in active:
        cols += ["FamilySize"]
    if "MISSING_FLAGS" in active:
        for c in ["Cabin", "HomePlanet", "Age", "CryoSleep"]:
            d[f"isna_{c}"] = d[f"{'Cab' if c == 'Cabin' else c}"].isna().astype(float) \
                if c != "Cabin" else d["Deck"].isna().astype(float)
            cols.append(f"isna_{c}")

    assert cols, "nenhuma feature selecionada"

    # Coerencia de tipo nas colunas categoricas usadas pelo LightGBM.
    for c in CATEGORICAL:
        if c in cols:
            d[c] = d[c].astype("category")
    for c in ["CryoSleep", "VIP"]:
        if c in cols:
            d[c] = d[c].astype("float")

    X = d[cols]
    return FeatureSet(
        X_train=X.iloc[:n_train].reset_index(drop=True),
        X_test=X.iloc[n_train:].reset_index(drop=True),
        y=y,
        groups=active,
    )
