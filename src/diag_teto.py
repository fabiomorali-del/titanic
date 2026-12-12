"""Diagnosticos de custo zero (parecer #2, itens 1-3). Decidem se 0.94 existe.

1) Calibracao + E[max p]  -> teto auto-avaliado do conjunto de informacao
2) Erro por decil de confianca -> dissolve o "paradoxo" do piso de ruido
3) Pureza k-NN da massa ambos-errados -> existe estrutura local recuperavel?
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors

ROOT = Path("/media/fabio/NVME Dados/Projetos/titanic")
RUN = ROOT / "colab_job/colab_runs/20261212-170055-7a3a26/outputs/state.json"
OUT = ROOT / "reports/diagnostico_teto.json"

TR = pd.read_csv(ROOT / "data/shared/train.csv")
y = np.asarray(TR.Transported.astype(int))
n = len(y)
st = json.loads(RUN.read_text())

P = {k: np.array(v) for k, v in st["cat"].items()}
P.update({k: np.array(v) for k, v in st["ft"].items()})
folds = list(range(5))

def oof_bundle(prefix, seeds):
    """Media de logits das seeds + o vetor por seed."""
    from scipy.special import logit, expit
    Z = np.mean([logit(np.clip(P[f"{prefix}_{s}"], 1e-6, 1 - 1e-6)) for s in seeds], axis=0)
    return expit(Z), {s: P[f"{prefix}_{s}"] for s in seeds}

def calib_emax(p, ytrue, tag):
    """Calibra isotonica out-of-fold e mede E[max p] e a acc real."""
    p_cal = np.zeros_like(p)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for tr, va in skf.split(p.reshape(-1, 1), ytrue):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p[tr], ytrue[tr])
        p_cal[va] = iso.predict(p[va])
    emax = float(np.mean(np.maximum(p_cal, 1 - p_cal)))
    acc = accuracy_score(ytrue, p_cal > 0.5)
    # bins de confiabilidade
    conf = np.maximum(p, 1 - p)
    bins = np.linspace(0.5, 1.0, 11)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
    rows = []
    for b in range(10):
        m = idx == b
        if m.sum() > 20:
            hit = ((p[m] > 0.5).astype(int) == ytrue[m]).mean()
            rows.append((f"{bins[b]:.2f}-{bins[b+1]:.2f}", int(m.sum()),
                         float(conf[m].mean()), float(hit)))
    print(f"\n  [{tag}]  acc={acc:.5f}   E[max p] calibrado={emax:.5f}"
          f"   gap acc-emax={acc-emax:+.5f}")
    print(f"    {'faixa conf':<12} {'n':>6} {'conf media':>10} {'acc real':>9} {'gap':>8}")
    for f_, cnt, cm, hit in rows:
        print(f"    {f_:<12} {cnt:>6} {cm:>10.4f} {hit:>9.4f} {hit-cm:>+8.4f}")
    return acc, emax, p_cal

print("=" * 74)
print("1) E[max p] CALIBRADO = teto auto-avaliado do conjunto de informacao")
print("=" * 74)
print("  Se acc ~ E[max p], o modelo esta usando toda a informacao que tem,")
print("  e o teto das 13 colunas esta medido. Se acc << E[max p], ha sinal")
print("  nao explorado (probabilidades afiadas demais / descalibradas).")

res = {}
for prefix, seeds in (("cat", [42, 7, 2024]), ("ft", [42, 7, 2024])):
    p, per = oof_bundle(prefix, seeds)
    acc, emax, pcal = calib_emax(p, y, prefix.upper())
    res[prefix] = dict(acc=acc, emax=emax, p=p, pcal=pcal)

from scipy.special import logit, expit
p_both = expit((logit(np.clip(res["cat"]["p"],1e-6,1-1e-6)) + logit(np.clip(res["ft"]["p"],1e-6,1-1e-6)))/2)
acc, emax, pcal = calib_emax(p_both, y, "CAT+FT")
res["both"] = dict(acc=acc, emax=emax, p=p_both, pcal=pcal)

print("\n" + "=" * 74)
print("2) O PARADOXO, RESOLVIDO: erro por decil de CONFIANCA (FT 3 seeds)")
print("=" * 74)
p_ft = res["ft"]["p"]
conf = np.maximum(p_ft, 1 - p_ft)
pred = (p_ft > 0.5).astype(int)
err = pred != y
q = np.quantile(conf, np.linspace(0, 1, 11))
print(f"  {'decil':<7} {'n':>6} {'conf med':>9} {'erro':>8} {'erros':>7}")
tot_err = 0
for i in range(10):
    m = (conf >= q[i]) & (conf <= q[i+1]) if i == 9 else (conf >= q[i]) & (conf < q[i+1])
    tot_err += err[m].sum()
    print(f"  {i+1:<7} {int(m.sum()):>6} {conf[m].mean():>9.4f} {err[m].mean():>8.4f} {int(err[m].sum()):>7}")
print(f"  total erros = {tot_err} de {n} = {tot_err/n:.4f}")
decis = conf >= 0.90
print(f"\n  nas predicoes CONFIANTES (conf>=0.90): n={int(decis.sum())}, "
      f"erro={err[decis].mean():.4f} ({int(err[decis].sum())} linhas)")
amb = conf < 0.70
print(f"  na massa AMBIGUA (conf<0.70):           n={int(amb.sum())}, "
      f"erro={err[amb].mean():.4f} ({int(err[amb].sum())} linhas)")
print("  -> o 'piso de 4%' era medido SO na faixa confiante. O erro total e")
print("     ~17% porque a massa ambigua concentra o resto. Sem paradoxo.")

print("\n" + "=" * 74)
print("3) PUREZA k-NN DA MASSA AMBOS-ERRADOS: ha estrutura local recuperavel?")
print("=" * 74)
import sys
sys.path.insert(0, str(ROOT / "src"))
from features import build_features

fs = build_features(TR, pd.read_csv(ROOT / "data/shared/test.csv"))
from features import CATEGORICAL
Xdf = fs.X_train.copy()
cat_cols = [c for c in Xdf.columns if c in CATEGORICAL]
for c in cat_cols:
    codes = pd.Categorical(Xdf[c].astype(str)).codes.astype(np.float64)
    Xdf[c] = np.where(codes < 0, np.nan, codes)
X = Xdf.values.astype(np.float64)
cat_mask = np.array([c in cat_cols for c in Xdf.columns])
med = np.nanmedian(X, axis=0)
X = np.where(np.isnan(X), med, X)
# one-hot das categoricas para k-NN fazer sentido (distancias)
oh = []
for j in np.where(cat_mask)[0]:
    vals = np.unique(X[:, j])
    for v in vals[1:]:
        oh.append((X[:, j] == v).astype(np.float64))
Xk = np.column_stack([X[:, ~cat_mask]] + oh) if oh else X[:, ~cat_mask]
mu, sd = Xk.mean(0), Xk.std(0)
Xk = (Xk - mu) / np.where(sd == 0, 1, sd)

e_cat = (res["cat"]["p"] > 0.5).astype(int) != y
e_ft = (res["ft"]["p"] > 0.5).astype(int) != y
both_wrong = e_cat & e_ft
both_right = ~e_cat & ~e_ft
print(f"  ambos errados: {int(both_wrong.sum())}   ambos certos: {int(both_right.sum())}")
print(f"  base rate glob al: {y.mean():.4f}")

k = 15
nn = NearestNeighbors(n_neighbors=k + 1).fit(Xk)
def purity(mask, label):
    idx = np.where(mask)[0]
    _, ind = nn.kneighbors(Xk[idx])
    ind = ind[:, 1:]  # deixa-um-fora
    nb_y = y[ind]
    own = y[idx][:, None]
    agree = (nb_y == own).mean()
    maj = np.where(nb_y.mean(1) > 0.5, 1, 0)
    acc_nb = (maj == y[idx]).mean()
    print(f"  {label:<22} n={len(idx):>5}  concordancia_vizinhos={agree:.4f}  "
          f"acc_do_voto_kNN={acc_nb:.4f}")

purity(both_wrong, "ambos-errados")
purity(both_right, "ambos-certos (ctrl)")
purity(np.ones(n, bool), "todas")

print("\n  LEITURA: se a pureza dos ambos-errados ~ base rate, aquela massa e")
print("  ruido/borda sem estrutura local -> representacao esta esgotada.")
print("  Se for MUITO abaixo (voto kNN pior que acaso), ha estrutura local")
print("  invertida (bizarro). Se o voto kNN acertar bem em ambos-errados,")
print("  existe sinal local que GBDT/TFM nao usam.")

Path(OUT).write_text(json.dumps({
    "acc": {k2: v["acc"] for k2, v in res.items()},
    "emax": {k2: v["emax"] for k2, v in res.items()},
}, indent=2))
print(f"\n-> {OUT}")
