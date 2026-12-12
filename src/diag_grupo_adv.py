"""Itens 4 e 7 do parecer: canal de grupo (unico nao-iid) + adversarial validation."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit, expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path("/media/fabio/NVME Dados/Projetos/titanic")
TR = pd.read_csv(ROOT / "data/shared/train.csv")
TE = pd.read_csv(ROOT / "data/shared/test.csv")
y = np.asarray(TR.Transported.astype(int))
for d in (TR, TE):
    d["grp"] = d.PassengerId.str.split("_").str[0].astype(int)

print("=" * 72)
print("4) CANAL DE GRUPO — o unico canal nao-iid. Especificacao correta.")
print("=" * 72)

# (a) sobreposicao de grupos treino<->teste, e distribuicao de tamanhos
gtr, gte = set(TR.grp), set(TE.grp)
inter = gtr & gte
print(f"  (a) grupos no train: {len(gtr)}   no test: {len(gte)}   "
      f"em comum: {len(inter)} ({len(inter)/len(gte)*100:.2f}% do test)")
sz_tr = TR.groupby("grp").size()
sz_te = TE.groupby("grp").size()
print(f"      tamanho medio train {sz_tr.mean():.2f}  test {sz_te.mean():.2f}")
print(f"      % linhas do test em grupo 2+: "
      f"{(sz_te.reindex(TE.grp.values).values > 1).mean()*100:.1f}%")
print(f"      MAIOR grupo do test: {sz_te.max()} membros")

# (c) concordancia de pares DENTRO de grupo no train
print("\n  (c) concordancia de pares dentro de grupo no TRAIN:")
pairs_agree, pairs_tot = 0, 0
for g, idx in TR.groupby("grp").groups.items():
    if len(idx) < 2:
        continue
    vals = TR.loc[idx, "Transported"].astype(int).values
    k = len(vals)
    pairs_tot += k * (k - 1) // 2
    pairs_agree += (vals.sum() * (vals.sum() - 1) // 2
                    + (k - vals.sum()) * (k - vals.sum() - 1) // 2)
p_agree = pairs_agree / pairs_tot
base = y.mean()
p_base = base**2 + (1 - base)**2
print(f"      pares {pairs_tot}  concordancia {p_agree:.4f}")
print(f"      esperado se independente {p_base:.4f}   "
      f"excesso bruto {p_agree-p_base:+.4f}")
# normalizado: quanto do maximo possivel
print(f"      excesso relativo ao maximo: "
      f"{(p_agree-p_base)/(1-p_base)*100:+.1f}%")

# (b) teto ORACULAR do canal: predizer pela maioria dos CO-MEMBROS (rotulos reais)
print("\n  (b) TETO do canal: predizer linha i pela maioria dos co-membros REAIS")
print("      (isto e o maximo que qualquer decodificacao de grupo poderia dar)")
sz = TR.grp.map(TR.grp.value_counts()).values
m2 = sz >= 2
idx_multi = np.where(m2)[0]
g_arr = TR.grp.values
y_arr = y
pred = np.full(len(y), -1)
ok = np.zeros(len(y), bool)
for i in idx_multi:
    peers = np.where(g_arr == g_arr[i])[0]
    peers = peers[peers != i]
    if len(peers) == 0:
        continue
    pred[i] = int(y_arr[peers].mean() > 0.5)
    ok[i] = True
acc_oracle = float((pred[ok] == y_arr[ok]).mean())
print(f"      linhas em grupo 2+: {int(ok.sum())} ({ok.mean()*100:.1f}%)")
print(f"      acc do voto de co-membros: {acc_oracle:.4f}  vs base {base:.4f} "
      f"({acc_oracle-base:+.4f})")
print(f"      -> canal de grupo vale no maximo {acc_oracle-base:+.4f} de acc,")
print(f"         e so nas {ok.mean()*100:.1f}% de linhas em grupo 2+.")
print(f"         no dataset inteiro isso e {(acc_oracle-base)*ok.mean():+.4f}.")
print(f"      Como os grupos NAO cruzam train/test (0 em comum), essa decodificacao")
print(f"      teria de usar rotulos do test — inexistentes. CANAL FECHADO.")

print("\n" + "=" * 72)
print("7) ADVERSARIAL VALIDATION: o test e distribucionalmente diferente?")
print("=" * 72)
def prep(d):
    out = pd.DataFrame()
    out["HomePlanet"] = d.HomePlanet.map({"Earth": 0, "Europa": 1, "Mars": 2})
    out["CryoSleep"] = d.CryoSleep.astype(float)
    out["Destination"] = d.Destination.map({"TRAPPIST-1e": 0, "55 Cancri e": 1, "PSO J318.5-22": 2})
    out["Age"] = d.Age
    cab = d.Cabin.str.split("/", expand=True)
    out["Deck"] = cab[0].map({v: i for i, v in enumerate(
        ["A", "B", "C", "D", "E", "F", "G", "T"])})
    out["CabNum"] = pd.to_numeric(cab[1], errors="coerce")
    out["Side"] = cab[2].map({"P": 0, "S": 1})
    for c in ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]:
        out[c.replace("Room", "Room")] = d[c]
    out["n_missing"] = d[["HomePlanet", "CryoSleep", "Destination", "Age", "Cabin",
                          "RoomService", "FoodCourt", "ShoppingMall", "Spa",
                          "VRDeck", "VIP"]].isna().sum(axis=1)
    out["is_group"] = d.grp.map(d.grp.value_counts()) if "grp" in d else 1
    out["grp_size"] = d.grp.map(d.grp.value_counts())
    out["pos"] = d.PassengerId.str.split("_").str[1].astype(int)
    return out

A = prep(TR)
B = prep(TE)
A["is_test"] = 0
B["is_test"] = 1
D = pd.concat([A, B], ignore_index=True)
Xadv, yadv = D.drop(columns=["is_test"]), D.is_test.values
skf = StratifiedKFold(5, shuffle=True, random_state=0)
aucs = []
for tr, va in skf.split(Xadv, yadv):
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    clf.fit(Xadv.iloc[tr], yadv[tr])
    aucs.append(roc_auc_score(yadv[va], clf.predict_proba(Xadv.iloc[va])[:, 1]))
print(f"  AUC adversarial (train vs test): {np.mean(aucs):.4f} +- {np.std(aucs):.4f}")
print(f"  -> AUC ~0.5 => mesma distribuicao; AUC alto => test diferente")
if np.mean(aucs) > 0.60:
    print("     HIPOTESE 1 (test mais dificil) NAO pode ser descartada.")
else:
    print("     HIPOTESE 1 (test distribucionalmente diferente) enfraquecida.")
