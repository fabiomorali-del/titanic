"""Le o resultado.json do run do Colab e imprime o veredito do eixo D.

Separa VERIFICADO (numero medido, com linha literal) de INFERIDO (o que o
numero implica). Compara com o baseline documentado do repo.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUN = sys.argv[1] if len(sys.argv) > 1 else "20261212-170055-7a3a26"
ROOT = Path("/media/fabio/NVME Dados/Projetos/titanic")
OUT = ROOT / "colab_job" / "colab_runs" / RUN / "outputs"

MDE_R1 = 0.005119
DOC_BASELINE = 0.80962          # src/cv.py DOCUMENTED_BASELINE["cv_mean"]
CATBOOST_OOF = 0.81100          # medido neste job, seed 42


def main() -> int:
    res_path = OUT / "resultado.json"
    if not res_path.exists():
        print(f"ainda nao existe: {res_path}")
        return 1
    res = json.loads(res_path.read_text())

    print("=" * 62)
    print("VERIFICADO — lido de", res_path)
    print("=" * 62)
    print(f"  seeds            {res.get('seeds')}")
    print(f"  n                {res.get('n')}")
    print(f"  has_token        {res.get('has_token')}")
    print(f"  used_gpu         {res.get('used_gpu')}")

    per = res.get("per_seed") or {}
    if not per:
        print("\n  per_seed VAZIO -> braco TabPFN nao rodou (token/GPU ausente)")
        return 1

    print(f"\n  {'seed':>6}  {'catboost':>9}  {'ft':>9}  {'delta_ft':>9}  "
          f"{'blend':>9}  {'oracle':>8}")
    for seed, v in per.items():
        print(f"  {seed:>6}  {v['acc_catboost']:>9.5f}  {v['acc_ft']:>9.5f}  "
              f"{v['delta_ft']:>+9.5f}  {v['delta_blend']:>+9.5f}  "
              f"{v['oracle_pair']:>8.5f}")

    pf = res.get("paired_ft") or {}
    pb = res.get("paired_blend") or {}
    print(f"\n  pareado FT vs CatBoost")
    print(f"    media        {pf.get('mean'):+.5f}")
    print(f"    IC95 corr.   [{pf.get('ci95_corrected', [None, None])[0]:+.5f}, "
          f"{pf.get('ci95_corrected', [None, None])[1]:+.5f}]")
    print(f"    p            {pf.get('p_value'):.4f}")
    print(f"    veredito     {res.get('verdict_ft')}")
    print(f"\n  pareado BLEND vs CatBoost")
    print(f"    media        {pb.get('mean'):+.5f}   p {pb.get('p_value'):.4f}   "
          f"veredito {res.get('verdict_blend')}")
    print(f"\n  MDE (r=1)      {res.get('mde_corrected_r1')}")

    means_ft = np.mean([v["acc_ft"] for v in per.values()])
    means_cat = np.mean([v["acc_catboost"] for v in per.values()])
    print("\n" + "=" * 62)
    print("INFERIDO — o que os numeros implicam")
    print("=" * 62)
    print(f"  acc media FT        {means_ft:.5f}")
    print(f"  acc media CatBoost  {means_cat:.5f}  (baseline documentado {DOC_BASELINE:.5f})")
    delta = means_ft - means_cat
    print(f"  delta FT-CatBoost   {delta:+.5f}")
    if delta >= MDE_R1 and (pf.get("ci95_corrected") or [0, 0])[0] > 0:
        print("  -> cruza o MDE com IC95 acima de zero: eixo D ENTRA")
    elif delta < 0:
        print("  -> FT pior que o baseline: eixo D SAI")
    else:
        print("  -> abaixo do MDE ou IC cruza zero: eixo D INCONCLUSIVO")
    print(f"  fracao do MDE       {delta / MDE_R1:+.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
