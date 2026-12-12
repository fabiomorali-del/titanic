"""Verificacao formal (z3) das regras duras e do pos-processamento (FASE 5).

Um SMT solver responde perguntas que teste empirico responde mal:
  - as regras duras sao mutuamente exclusivas? (duas regras conflitantes fazem
    o pos-processamento depender da ordem de aplicacao)
  - existe alguma atribuicao de HomePlanet/CryoSleep/Age em que as duas regras
    deem respostas opostas? Se sim, aplicar ambas e inseguro.
  - o conjunto (Mars, Age<13) e subconjunto de "transported = True" no dado?
    Isso se checa empiricamente; aqui checamos a LOGICA das regras.

Rodar: .venv/bin/python src/verify_rules.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import z3

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "shared"
OUT = ROOT / "reports" / "rules_z3.json"

PLANETS = ["Earth", "Europa", "Mars"]
HARD_RULES = {
    "mars_child": {"HomePlanet": "Mars", "Age<13": True},
    "europa_cryo": {"HomePlanet": "Europa", "CryoSleep": True},
}


def rule_matches(sol_planet, sol_cryo, sol_age, spec) -> z3.BoolRef:
    cond = z3.BoolVal(True)
    if "HomePlanet" in spec:
        cond = z3.And(cond, sol_planet == z3.StringVal(spec["HomePlanet"]))
    if "CryoSleep" in spec:
        cond = z3.And(cond, sol_cryo == z3.BoolVal(spec["CryoSleep"]))
    if spec.get("Age<13"):
        cond = z3.And(cond, sol_age < 13)
    return cond


def check_exclusive() -> dict:
    planet = z3.String("HomePlanet")
    cryo = z3.Bool("CryoSleep")
    age = z3.Real("Age")

    solver = z3.Solver()
    solver.add(planet == z3.StringVal("Earth")) if False else None
    solver.add(z3.Or([planet == z3.StringVal(p) for p in PLANETS]))
    solver.add(age >= 0, age <= 100)

    names = list(HARD_RULES)
    m0 = rule_matches(planet, cryo, age, HARD_RULES[names[0]])
    m1 = rule_matches(planet, cryo, age, HARD_RULES[names[1]])
    solver.add(z3.And(m0, m1))

    sat = solver.check()
    result = {"both_match_satisfiable": str(sat) == "sat"}
    if sat == z3.sat:
        model = solver.model()
        result["witness"] = {
            "HomePlanet": str(model.eval(planet)),
            "CryoSleep": str(model.eval(cryo)),
            "Age": str(model.eval(age)),
        }
    return result


def check_coverage_vs_data() -> dict:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    def cover(df: pd.DataFrame) -> dict:
        m1 = (df.HomePlanet == "Mars") & (df.Age < 13)
        m2 = (df.HomePlanet == "Europa") & (df.CryoSleep == True)  # noqa: E712
        return {
            "mars_child": int(m1.sum()),
            "europa_cryo": int(m2.sum()),
            "union": int((m1 | m2).sum()),
            "overlap": int((m1 & m2).sum()),
            "pct": round(float((m1 | m2).mean() * 100), 2),
        }

    return {"train": cover(train), "test": cover(test)}


def check_rule_confidence() -> dict:
    """Checa empiricamente: a regra e 100% consistente no train?"""
    train = pd.read_csv(DATA / "train.csv")
    out = {}
    m1 = (train.HomePlanet == "Mars") & (train.Age < 13)
    m2 = (train.HomePlanet == "Europa") & (train.CryoSleep == True)  # noqa: E712
    out["mars_child"] = {
        "n": int(m1.sum()),
        "transported": int(train.loc[m1, "Transported"].sum()),
        "violations": int((~train.loc[m1, "Transported"]).sum()),
    }
    out["europa_cryo"] = {
        "n": int(m2.sum()),
        "transported": int(train.loc[m2, "Transported"].sum()),
        "violations": int((~train.loc[m2, "Transported"]).sum()),
    }
    return out


def main() -> int:
    results = {
        "exclusivity": check_exclusive(),
        "coverage": check_coverage_vs_data(),
        "confidence": check_rule_confidence(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))
    print(f"\nescrito: {OUT}")

    excl = results["exclusivity"]["both_match_satisfiable"]
    print(f"\nVERIFICADO: regras se sobrepoem? {'SIM (aplicar ambas exige ordem)' if excl else 'NAO'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
