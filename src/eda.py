"""EDA reproduzivel do Spaceship Titanic.

Regenera o perfil estatistico de docs/profile.json e as regras deterministicas
de docs/rules_check.json a partir de data/shared/, reconferindo o sha256 dos
tres CSVs antes de qualquer calculo.

Uso:
    .venv/bin/python src/eda.py            # compara com os arquivos versionados
    .venv/bin/python src/eda.py --write    # grava docs/profile.generated.json

Nunca sobrescreve docs/profile.json: ele e a base de comparacao do projeto.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
DOCS = ROOT / "docs"

EXPECTED_SHA256 = {
    "train.csv": "17336d553f49ebdf6ecb266d2b5d3746e5dd308445f7c7864141c4f28d2a88d0",
    "test.csv": "3c02b0703423d27d51a657a111b15a37b8d03b3c1de325e3a1e6b26f6572fc88",
    "sample_submission.csv": "c77c0a5ed1f3d2728d6add6079266a543d12755aebaf00f230ff1966b364ebed",
}

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def verify_hashes() -> None:
    """Aborta se qualquer CSV nao bater com o hash registrado no AGENTS.md."""
    bad = []
    for name, expected in EXPECTED_SHA256.items():
        path = DATA / name
        if not path.exists():
            bad.append(f"{name}: ausente")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            bad.append(f"{name}: esperado {expected[:16]}... obtido {actual[:16]}...")
    if bad:
        raise SystemExit("sha256 divergente, abortando:\n  " + "\n  ".join(bad))
    print("sha256: 3/3 OK")


def _rate(frame: pd.DataFrame, mask: pd.Series) -> dict:
    n = int(mask.sum())
    return {"n": n, "rate": round(float(frame.loc[mask, "Transported"].mean()), 4)}


def build_profile(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    total = train[SPEND].sum(axis=1, min_count=1)
    group = train.PassengerId.str.split("_").str[0]
    # Tamanho de grupo e medido POR GRUPO (nao por linha): 8693/6217 = 1.398,
    # e 77.29% dos 6217 grupos sao de tamanho 1.
    counts = group.value_counts()

    def target_table(series: pd.Series) -> dict:
        # Grupos NaN ficam de fora: o perfil versionado nao os inclui.
        out = {}
        for key, grp in series.dropna().groupby(series.dropna()):
            out[str(key)] = {
                "mean": round(float(train.loc[grp.index, "Transported"].mean()), 4),
                "size": float(len(grp)),
            }
        return out

    cabin = train.Cabin.str.split("/", expand=True)
    deck = cabin[0]
    deck_tbl = {}
    for key, grp in deck.dropna().groupby(deck.dropna()):
        deck_tbl[str(key)] = {
            "mean": round(float(train.loc[grp.index, "Transported"].mean()), 4),
            "size": float(len(grp)),
        }

    cryo_tbl = {}
    for key, grp in train.groupby(train.CryoSleep.fillna("nan"), dropna=False):
        cryo_tbl[str(key)] = {
            "mean": round(float(grp.Transported.mean()), 4),
            "n": int(len(grp)),
        }

    dest_tbl = {}
    for key, grp in train.dropna(subset=["Destination"]).groupby("Destination"):
        dest_tbl[str(key)] = {
            "mean": round(float(grp.Transported.mean()), 4),
            "n": int(len(grp)),
        }

    missing = {}
    for col in train.columns:
        missing[col] = {
            "train": round(float(train[col].isna().mean() * 100), 2),
            "test": (
                None
                if col == "Transported"
                else (round(float(test[col].isna().mean() * 100), 2)
                      if test[col].isna().any() or col in test.columns
                      else None)
            ),
        }

    nonnull_total = total.dropna()
    children = train.Age < 13
    mars_child = (train.HomePlanet == "Mars") & children
    europa_cryo = (train.HomePlanet == "Europa") & (train.CryoSleep == True)  # noqa: E712

    return {
        "shape": {
            "train": list(train.shape),
            "test": list(test.shape),
            "sample": [int(len(test)), 2],
        },
        "target_rate": round(float(train.Transported.mean()), 5),
        "target_counts": {
            "true": int(train.Transported.sum()),
            "false": int((~train.Transported).sum()),
        },
        "missing_pct": missing,
        "deck_target": deck_tbl,
        "home_target": target_table(train.HomePlanet),
        "cryo_target": cryo_tbl,
        "dest_target": dest_tbl,
        "group_size": {
            "n_groups": int(group.nunique()),
            "mean": round(float(counts.mean()), 3),
            "max": int(counts.max()),
            "pct_solo": round(float((counts == 1).mean() * 100), 2),
        },
        "age": {
            "min": float(train.Age.min()),
            "max": float(train.Age.max()),
            "median": float(train.Age.median()),
            "pct_under13": round(float((train.Age < 13).mean() * 100), 2),
            "pct_under18": round(float((train.Age < 18).mean() * 100), 2),
        },
        "spend": {
            "pct_zero_total_of_nonnull": round(
                float((nonnull_total == 0).mean() * 100), 2
            ),
            "max_total": float(nonnull_total.max()),
            "median_total": float(nonnull_total.median()),
        },
        "spend_target_zero": round(
            float(train.loc[total == 0, "Transported"].mean()), 4
        ),
        "spend_target_pos": round(
            float(train.loc[total > 0, "Transported"].mean()), 4
        ),
        "corr_total_target": round(
            float(total.corr(train.Transported.astype(float))), 4
        ),
        "vip": {"n": int((train.VIP == True).sum()), "nulls": int(train.VIP.isna().sum())},  # noqa: E712
        "cabin_distinct": int(train.Cabin.nunique(dropna=True)),
        "name_dup": int(train.Name.duplicated().sum()),
        "children_transported_rate": round(float(train.loc[children, "Transported"].mean()), 4),
        "n_children": int(children.sum()),
        "mars_children": _rate(train, mars_child),
        "europa_cryo": _rate(train, europa_cryo),
    }


def build_rules_check(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    total_tr = train[SPEND].sum(axis=1, min_count=1)
    total_te = test[SPEND].sum(axis=1, min_count=1)

    child_tr = train.Age < 13
    child_te = test.Age < 13
    mars_child_tr = (train.HomePlanet == "Mars") & child_tr
    mars_child_te = (test.HomePlanet == "Mars") & child_te
    europa_cryo_tr = (train.HomePlanet == "Europa") & (train.CryoSleep == True)  # noqa: E712
    europa_cryo_te = (test.HomePlanet == "Europa") & (test.CryoSleep == True)  # noqa: E712
    mars_cryo_tr = (train.HomePlanet == "Mars") & (train.CryoSleep == True)  # noqa: E712
    earth_cryo_tr = (train.HomePlanet == "Earth") & (train.CryoSleep == True)  # noqa: E712

    hard_tr = mars_child_tr | europa_cryo_tr
    hard_te = mars_child_te | europa_cryo_te

    return {
        "children": _rate(train, child_tr),
        "mars_children_le12": _rate(train, mars_child_tr),
        "europa_cryo": _rate(train, europa_cryo_tr),
        "mars_cryo": _rate(train, mars_cryo_tr),
        "earth_cryo": _rate(train, earth_cryo_tr),
        "no_spend": _rate(train, total_tr == 0),
        "spend_pos": _rate(train, total_tr > 0),
        "hard_rules_train": {
            "mars_child": int(mars_child_tr.sum()),
            "europa_cryo": int(europa_cryo_tr.sum()),
            "pct": round(float(hard_tr.mean() * 100), 2),
        },
        "hard_rules_test": {
            "mars_child": int(mars_child_te.sum()),
            "europa_cryo": int(europa_cryo_te.sum()),
            "pct": round(float(hard_te.mean() * 100), 2),
        },
        "rows_with_any_nan_train": int(train.isna().any(axis=1).sum()),
        "rows_with_any_nan_test": int(test.isna().any(axis=1).sum()),
    }


def diff(stored: dict, fresh: dict, path: str = "") -> list[str]:
    lines = []
    if isinstance(stored, dict) and isinstance(fresh, dict):
        for key in stored:
            if key not in fresh:
                lines.append(f"{path}/{key}: ausente no regenerado")
                continue
            lines.extend(diff(stored[key], fresh[key], f"{path}/{key}"))
        for key in fresh:
            if key not in stored:
                lines.append(f"{path}/{key}: novo, nao estava no versionado")
    elif stored != fresh:
        lines.append(f"{path}: versionado={stored!r} regenerado={fresh!r}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="grava docs/profile.generated.json")
    args = ap.parse_args()

    verify_hashes()
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    profile = build_profile(train, test)
    rules = build_rules_check(train, test)

    if args.write:
        out = DOCS / "profile.generated.json"
        out.write_text(json.dumps(profile, indent=1, ensure_ascii=False) + "\n")
        print(f"escrito: {out}")

    for name, fresh, stored_name in (
        ("profile", profile, "profile.json"),
        ("rules_check", rules, "rules_check.json"),
    ):
        stored_path = DOCS / stored_name
        if not stored_path.exists():
            print(f"{name}: {stored_name} ausente, nada a comparar")
            continue
        stored = json.loads(stored_path.read_text())
        changes = diff(stored, fresh)
        if not changes:
            print(f"{name}: identico ao {stored_name}")
        else:
            print(f"{name}: {len(changes)} divergencia(s) contra {stored_name}")
            for line in changes:
                print(f"  {line}")

    sanity = [
        ("n_children <= len(train)", profile["n_children"] <= len(train)),
        ("mars_children.n <= n_children", profile["mars_children"]["n"] <= profile["n_children"]),
        ("group.n_groups <= len(train)", profile["group_size"]["n_groups"] <= len(train)),
        ("deck sizes somam <= train", sum(v["size"] for v in profile["deck_target"].values()) <= len(train)),
        ("cryo n somam train", sum(v["n"] for v in profile["cryo_target"].values()) == len(train)),
    ]
    ok = all(flag for _, flag in sanity)
    for label, flag in sanity:
        print(f"  [{'OK' if flag else 'FALHA'}] {label}")
    if not ok:
        raise SystemExit("checagem de plausibilidade falhou")
    return 0


if __name__ == "__main__":
    sys.exit(main())
