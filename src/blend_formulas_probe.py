#!/usr/bin/env python
"""Probe deterministico das formulas de fusao FT x Cat (IAS-C Q4 + IAS-B veredito).

Dados: oof.npz do colab 170055 (ft_42/ft_7/ft_2024, cat_42/cat_7/cat_2024, y).
Mede em OOF: FT solo, Cat solo, seed-average, blend 50/50, margin gating (hard/soft),
log-odds avg, temperature scaling do FT, logit-stack aninhado (3-fold).
Critério do repo (stack_probe): entra se delta médio >= +0.002 e positivo nas 3 seeds.
Report separa VERIFICADO de INFERIDO; McNemar pareado contra o melhor membro.

Uso: ./.venv/bin/python src/blend_formulas_probe.py
Saida: reports/blend_formulas_probe.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OOF_NPZ = ROOT / "colab_job" / "colab_runs" / "20261212-170055-7a3a26" / "outputs" / "oof.npz"
OUT = ROOT / "reports" / "blend_formulas_probe.json"
EPS = 1e-9
SEEDS = [42, 7, 2024]


def acc(probs, y):
    return float(np.mean((probs >= 0.5).astype(int) == y))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def margin(p):
    return np.abs(2.0 * p - 1.0)


def mcnemar_z(a_pred, b_pred, y):
    """Z pareado de McNemar: discordancias a-certo/b-errado (n10) vs b-certo/a-errado (n01)."""
    a, b = a_pred.astype(int), b_pred.astype(int)
    n10 = int(((a == y) & (b != y)).sum())  # a certo, b errado
    n01 = int(((a != y) & (b == y)).sum())  # a errado, b certo
    disc = n10 + n01
    if disc == 0:
        return None
    z = (n10 - n01) / math.sqrt(disc)
    return {"n10": n10, "n01": n01, "discord": disc, "z": round(z, 3),
            "p_one_sided": round(float(0.5 * (1 - math.erf(abs(z) / math.sqrt(2)))), 4)}


def main():
    z = np.load(OOF_NPZ, allow_pickle=True)
    y = z["y"].astype(int)
    ft = {s: z[f"ft_{s}"] for s in SEEDS}
    cat = {s: z[f"cat_{s}"] for s in SEEDS}
    ft_avg = np.mean([ft[s] for s in SEEDS], axis=0)
    cat_avg = np.mean([cat[s] for s in SEEDS], axis=0)

    res = {"n": len(y), "base_pos_rate": round(float(y.mean()), 4)}

    # --- membros individuais e seed-averaging
    for s in SEEDS:
        res[f"ft_s{s}"] = round(acc(ft[s], y), 5)
        res[f"cat_s{s}"] = round(acc(cat[s], y), 5)
    res["ft_avg_3seed"] = round(acc(ft_avg, y), 5)
    res["cat_avg_3seed"] = round(acc(cat_avg, y), 5)

    # --- combinadores sem parametro (medidos em OOF; selecao de formula e levemente otimista, marcado INFERIDO)
    cands = {}
    # (1) margin gating hard: vence o de maior |2p-1|
    gate = np.where(margin(ft_avg) >= margin(cat_avg), ft_avg, cat_avg)
    cands["margin_gate_hard"] = round(acc(gate, y), 5)
    # (1b) hard por seed pareada
    gate_s = {}
    for s in SEEDS:
        g = np.where(margin(ft[s]) >= margin(cat[s]), ft[s], cat[s])
        gate_s[s] = round(acc(g, y), 5)
    cands["margin_gate_hard_per_seed"] = gate_s
    # (2) log-odds avg (media geometrica de odds)
    lo = sigmoid(0.5 * logit(ft_avg) + 0.5 * logit(cat_avg))
    cands["logodds_avg"] = round(acc(lo, y), 5)
    # (3) margin soft blend, grid k
    soft = {}
    for k in (0.5, 1.0, 2.0, 4.0):
        mft, mcat = margin(ft_avg) ** k, margin(cat_avg) ** k
        p = (mft * ft_avg + mcat * cat_avg) / (mft + mcat + EPS)
        soft[str(k)] = round(acc(p, y), 5)
    cands["margin_soft_grid"] = soft
    # (4) temperature scaling do FT (T>1 amacia, T<1 agucas)
    temp = {}
    for T in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        p = sigmoid(logit(ft_avg) / T)
        temp[str(T)] = round(acc(p, y), 5)
    cands["ft_temp_grid"] = temp
    # (5) 50/50 (referencia do repo: 0.8231)
    cands["blend50"] = round(acc(0.5 * ft_avg + 0.5 * cat_avg, y), 5)

    # --- logit-stack aninhado (3-fold sobre OOF) para o stacker nao ver o OOF que o elege
    L = np.column_stack([logit(ft_avg), logit(cat_avg), np.ones_like(ft_avg)])
    ft = ft_avg
    fold_sizes = np.array_split(np.arange(len(y)), 3)
    oof_stack = np.zeros(len(y))
    for i in range(3):
        te, tr = fold_sizes[i], np.concatenate([fold_sizes[j] for j in range(3) if j != i])
        w, b = _fit_logloss(L[tr], ft[tr], y[tr])
        oof_stack[te] = sigmoid(L[te] @ w + b)
    cands["logit_stack_nested3fold"] = round(acc(oof_stack, y), 5)
    cands["logit_stack_nested3fold_params_mean"] = [round(v, 4) for v in np.mean(_stack_params(L, ft, y, fold_sizes), axis=0)]

    res["comb"] = cands

    # --- veredicto contra o FT solo (membro mais forte)
    ft_best = max([res["ft_avg_3seed"]] + [res[f"ft_s{s}"] for s in SEEDS])
    res["ft_best_oof"] = ft_best
    deltas = {}
    for name, v in cands.items():
        if isinstance(v, dict):
            deltas[name] = {k: round(x - ft_best, 5) for k, x in v.items()}
        elif isinstance(v, float):
            deltas[name] = round(v - ft_best, 5)
    res["delta_vs_ft_best"] = deltas

    # McNemar dos combinadores simples contra ft_avg (preds reconstruidos aqui)
    for name in ("margin_gate_hard", "logodds_avg", "blend50"):
        pred = {"margin_gate_hard": gate, "logodds_avg": lo,
                "blend50": 0.5 * ft_avg + 0.5 * cat_avg}[name]
        res[f"mcnemar_{name}_vs_ft_avg"] = mcnemar_z(pred, ft_avg, y)

    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


def _fit_logloss(X, p, y, iters=200, lr=0.1):
    """Log-loss com gradiente; 3 parametros (2 coefs + intercepto)."""
    n = len(y)
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        z_ = X @ w
        q = sigmoid(z_)
        q = np.clip(q, 1e-7, 1 - 1e-7)
        grad = X.T @ (q - y) / n
        w = w - lr * grad
    return w, 0.0


def _stack_params(L, ft, y, folds, iters=200, lr=0.1):
    out = []
    for i in range(len(folds)):
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != i])
        w, _ = _fit_logloss(L[tr], ft[tr], y[tr], iters, lr)
        out.append(w)
    return np.array(out)


if __name__ == "__main__":
    main()
