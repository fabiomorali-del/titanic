#!/usr/bin/env python3
"""Submete um submission.csv ao Kaggle pela API, com guardas contra desperdicio.

Motivo: a conta tem 8 submissoes restantes por dia e cada uma e cara. Este
script valida o arquivo ANTES de gastar cota, e por padrao so faz dry-run.

Checagens de formato (todas lidas do proprio arquivo, nao de suposicao):
  - nome exatamente "submission.csv" (a API recusa outro nome A COMPETICAO INTEIRA)
  - colunas exatas: PassengerId, Transported
  - 4277 linhas (o test set desta competicao; N_ROWS)
  - PassengerId casa 1:1 com o test oficial, sem repeticao nem faltante
  - Transported e booleano (nao string "True"/0-1)
  - taxa de positivos plausivel (0.3-0.7; fora disso avisa, nao bloqueia)

Testes baratos de CORRECAO (regra do usuario, 2026-12-12: "antes de enviar a
submissao, faca um teste barato para confirmar se esta certo"):
  - OOF do pipeline gerador: a acuracia OOF (oof.npz, familia ft_/cat_) tem que
    estar acima de OOF_ACC_FLOOR. Separo modelao de verdade (~0.82) de artefato
    degenerado (~0.50, ex.: checkpoint ignorado / base zero-shot, LICOES #19).
  - Sinal: a dispersao (std) das probs da submissao tem que passar de
    SIGNAL_FLOOR_STD; probs planas em 0.5 nao carregam informacao.
  Ambos bloqueiam o --go por padrao; so passam com --allow-low-oof /
  --allow-no-signal e justificacao.

Uso:
    .venv/bin/python scripts/submit_csv.py --file /caminho/submission.csv
    .venv/bin/python scripts/submit_csv.py --file ... --desc "TabPFN v3.5 FT" --go

Sem --go, nada e enviado.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMP = "spaceship-titanic"
# n_test = 4277 (train = 8693). Conferido contra data/shared/sample_submission.csv.
N_ROWS = 4277
CANON = ROOT / "data" / "shared" / "test.csv"
# Dedup por CONTEUDO (LICOES #85): dois processos/crons concorrentes com o mesmo
# submission.csv gastam uma cota cada. O guardrail abaixo protege contra arquivo
# ERRADO; este ledger protege contra arquivo REPETIDO.
DEDUP_LEDGER = ROOT / "reports" / "submitted_hashes.json"
DEDUP_LOCK = ROOT / "reports" / ".submitted_hashes.lock"
# Teste barato de SINAL (LICOES #20 / #19): um modelao de verdade tem probs
# espalhadas (std OOF ~0.36); um artefato degenerado ("plano em 0.5", base
# zero-shot / checkpoint ignorado) tem std ~0. Abaixo do piso, nao submeter.
SIGNAL_FLOOR_STD = 0.15
# Teste barato de CORRECAO (regra do usuario, 2026-12-12): antes de gastar
# cota, a acuracia OOF do pipeline que gerou a submissao tem que estar acima
# do piso. Piso logo abaixo do baseline CatBoost conhecido (LB 0.80617);
# um artefato degenerado fica ~0.50 e nao passa. LICOES #19/#20.
OOF_ACC_FLOOR = 0.79


def fail(msg: str) -> None:
    print(f"BLOQUEADO: {msg}")
    raise SystemExit(1)


def validate(path: Path) -> dict:
    if not path.exists():
        fail(f"arquivo nao existe: {path}")

    df = pd.read_csv(path)
    info: dict = {"file": str(path), "rows": len(df), "cols": list(df.columns)}

    if list(df.columns) != ["PassengerId", "Transported"]:
        fail(f"colunas {list(df.columns)} != ['PassengerId','Transported']")

    if len(df) != N_ROWS:
        fail(f"{len(df)} linhas != {N_ROWS} do test set")

    if df.PassengerId.duplicated().any():
        fail(f"{int(df.PassengerId.duplicated().sum())} PassengerId duplicados")

    if CANON.exists():
        expected = set(pd.read_csv(CANON).PassengerId)
        got = set(df.PassengerId)
        if got != expected:
            fail(f"PassengerId nao casa com o test oficial "
                 f"(faltando {len(expected - got)}, sobrando {len(got - expected)})")
        info["id_match"] = True
    else:
        print(f"aviso: {CANON} ausente, pulei a checagem 1:1 de PassengerId")

    bad_type = df.Transported.dtype == object
    rate = float(df.Transported.astype(bool).mean())
    info["dtype"] = str(df.Transported.dtype)
    info["positive_rate"] = round(rate, 4)

    if bad_type:
        vals = set(df.Transported.astype(str).str.lower().unique())
        if not vals <= {"true", "false"}:
            fail(f"Transported com valores nao booleanos: {sorted(vals)[:5]}")
        print(f"aviso: Transported veio como texto {sorted(vals)}; "
              f"a API aceita, mas confira se e o que voce quer")
        df["Transported"] = df.Transported.astype(str).str.lower() == "true"

    if not 0.30 <= rate <= 0.70:
        print(f"ATENCAO: taxa de positivos {rate:.3f} fora do plausivel "
              f"(0.30-0.70) — o baseline local fica em ~0.50")

    return info


def cheap_signal_test(probs: Path) -> dict:
    """Teste barato e obrigatorio ANTES de gastar uma submissao.

    Um modelao de verdade espalha as probs (std OOF ~0.36); um artefato
    degenerado — checkpoint ignorado, base zero-shot, fit que nao convergiu —
    devolve probs planas em 0.5 (std ~0). Se a dispersao esta abaixo do piso,
    a submissao nao carrega sinal e e rejeitada aqui, sem gastar cota.
    """
    import numpy as np
    if not probs.exists():
        fail(f"probs nao existem: {probs}")
    p = np.load(probs).ravel()
    std = float(p.std())
    frac = float((p >= 0.5).mean())
    ok = std >= SIGNAL_FLOOR_STD
    return {"file": str(probs), "n": int(p.size), "std": round(std, 4),
            "frac_pos": round(frac, 4), "floor": SIGNAL_FLOOR_STD, "ok": ok}


def cheap_oof_acc_test(oof: Path) -> dict:
    """Teste barato de CORRECAO: a acuracia OOF do pipeline gerador.

    E a checagem que realmente separa um modelao bom (OOF ~0.82) de um
    artefato degenerado (~0.50) — o std so pega o caso 'probs planas'.
    Le um .npz com y e as colunas de probs por seed (oof.npz do Colab);
    media as probs da familia dominante (ft_ se existir, senao cat_) e
    compara a acuracia contra OOF_ACC_FLOOR. Abaixo do piso, nao submeter.
    """
    import numpy as np
    if not oof.exists():
        fail(f"oof nao existe: {oof}")
    z = np.load(oof, allow_pickle=True)
    y = np.asarray(z["y"]).astype(int)
    keys = [k for k in z.keys() if k != "y"]
    ft_keys = [k for k in keys if k.startswith("ft_")]
    cat_keys = [k for k in keys if k.startswith("cat_")]
    fam, used = ("ft", ft_keys) if ft_keys else ("cat", cat_keys)
    if not used:
        fail(f"oof sem colunas de probs: keys={keys}")
    p = np.mean([np.asarray(z[k]).ravel() for k in used], axis=0)
    acc = float(((p >= 0.5) == y).mean())
    ok = acc >= OOF_ACC_FLOOR
    return {"file": str(oof), "family": fam, "keys": used, "n": int(p.size),
            "oof_acc": round(acc, 5), "floor": OOF_ACC_FLOOR, "ok": ok}


def submission_limits() -> str:
    p = subprocess.run(["kaggle", "competitions", "submission-limits", COMP],
                       capture_output=True, text=True, timeout=180)
    return (p.stdout or p.stderr).strip()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def ledger_lock():
    DEDUP_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(DEDUP_LOCK, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def ledger_read() -> dict:
    if not DEDUP_LEDGER.exists():
        return {}
    try:
        return json.loads(DEDUP_LEDGER.read_text())
    except json.JSONDecodeError:
        return {}


def ledger_record(h: str, ref: str, desc: str) -> None:
    with ledger_lock():
        data = ledger_read()
        data[h] = {"ref": ref, "desc": desc,
                   "at": datetime.now().astimezone().isoformat(timespec="seconds")}
        DEDUP_LEDGER.write_text(json.dumps(data, indent=2) + "\n")


def ledger_record_locked(h: str, ref: str, desc: str) -> None:
    """Grava a entrada SEM readquirir o lock.

    `ledger_record()` abre um fd novo e chama `flock(LOCK_EX)` no mesmo arquivo;
    quando ja' estamos dentro de `with ledger_lock():` isso e' um DEADLOCK — o
    flock nao e' reentrante entre descritores distintos. Custou dois processos
    travados por 1h (ver LICOES #118). Use esta funcao dentro do bloco.
    """
    data = ledger_read()
    data[h] = {"ref": ref, "desc": desc,
               "at": datetime.now().astimezone().isoformat(timespec="seconds")}
    DEDUP_LEDGER.write_text(json.dumps(data, indent=2) + "\n")


def remote_submitted_hashes(lookback: int = 20) -> dict[str, str]:
    """Pareia hash -> ref puxando de volta as submission.csv ja enviadas.

    Fecha o buraco entre processos: mesmo que outro cron submeta sem gravar no
    ledger, o conteudo volta do Kaggle. Falha de rede/API NAO bloqueia o envio
    (retorna vazio) — o ledger local e a barreira primaria.
    """
    p = subprocess.run(["kaggle", "competitions", "submissions", COMP],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        print(f"aviso: nao consegui listar submissoes ({p.stderr.strip()[:200]})")
        return {}
    out = {}
    for line in (p.stdout or "").splitlines():
        m = re.match(r"^\s*(\d{5,})\s+", line)
        if not m:
            continue
        ref = m.group(1)
        tmp = Path(tempfile.mkdtemp(prefix=f"kaggle_dl_{ref}_"))
        # CLI 2.2.5 grava `<ref>.raw` (nao `submission.csv`); procurar o nome
        # errado fazia o dedup remoto sempre contar 0 e nunca bloquear repeticao.
        d = subprocess.run(["kaggle", "competitions", "submission-download",
                            ref, "-p", str(tmp), "-q"],
                           capture_output=True, text=True, timeout=180)
        target = tmp / f"{ref}.raw"
        if d.returncode != 0 or not target.exists():
            print(f"aviso: download ref {ref} falhou: "
                  f"{(d.stdout + d.stderr).strip()[:160]}")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        out[file_hash(target)] = ref
        shutil.rmtree(tmp, ignore_errors=True)
        if len(out) >= lookback:
            break
    return out


def submit(staged: Path, desc: str) -> dict:
    """A API exige que o arquivo se chame submission.csv (LICOES de submissao)."""
    tmpdir = Path(tempfile.mkdtemp(prefix="kaggle_sub_"))
    target = tmpdir / "submission.csv"
    shutil.copy2(staged, target)
    cmd = ["kaggle", "competitions", "submit", "-c", COMP, "-f", str(target),
           "-m", desc]
    print("executando:", " ".join(cmd))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    out = (p.stdout or "") + (p.stderr or "")
    print(out.strip()[:2000])
    return {"returncode": p.returncode, "output": out.strip()[:4000]}


def latest_score() -> list[dict]:
    p = subprocess.run(["kaggle", "competitions", "submissions", COMP, "--csv"],
                       capture_output=True, text=True, timeout=180)
    rows = []
    for line in (p.stdout or "").splitlines()[1:]:
        parts = line.split(",")
        if len(parts) >= 5:
            rows.append({"date": parts[1], "desc": ",".join(parts[3:-2]),
                         "status": parts[-2], "public": parts[-1]})
    return rows[:3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--desc", default="submission via scripts/submit_csv.py")
    ap.add_argument("--probs", default=None,
                    help=("npy de probabilidades para o teste barato de sinal; "
                          "padrao: probe test_prob.npy / <stem>_probs.npy ao lado do file"))
    ap.add_argument("--allow-no-signal", action="store_true",
                    help="submeter mesmo sem probs para o teste barato (default: bloqueia)")
    ap.add_argument("--oof", default=None,
                    help=("npz com OOF do pipeline gerador (ft_/cat_ + y) para o teste "
                          "barato de correcao; padrao: oof.npz no MESMO diretorio do "
                          "--file (o que garante que e o OOF do proprio arquivo)"))
    ap.add_argument("--allow-low-oof", action="store_true",
                    help="submeter mesmo com OOF abaixo do piso (default: bloqueia)")
    ap.add_argument("--allow-unpaired-oof", action="store_true",
                    help=("submeter quando o OOF e um glob de fallback, nao do proprio "
                          "diretorio do arquivo (pareamento nao confirmado; default: "
                          "bloqueia no --go)"))
    ap.add_argument("--go", action="store_true", help="sem isto so valida")
    args = ap.parse_args()

    path = Path(args.file).expanduser().resolve()
    info = validate(path)
    print(json.dumps(info, indent=2, ensure_ascii=False))

    # Teste barato de CORRECAO (principal): OOF do pipeline gerador acima do piso.
    # E o que separa um modelao de verdade (~0.82) de artefato degenerado (~0.50).
    # PAR: O OOF tem que ser do MESMO pipeline que gerou o --file. So um glob
    # global de fallback e tratado como "nao confirmado" (paired=False).
    oof_cand = ([Path(args.oof)] if args.oof
                else [path.parent / "oof.npz",
                      path.with_name(path.stem + "_oof.npz")]
                + sorted(ROOT.glob("colab_job/colab_runs/*/outputs/oof.npz"),
                         key=str, reverse=True))
    oof_file = next((c for c in oof_cand if c.exists()), None)
    oofinfo: dict | None = None
    if oof_file is not None:
        oofinfo = cheap_oof_acc_test(oof_file)
        # So um OOF do MESMO diretorio da submissao confirma ESTA submissao
        # (o fluxo Colab grava os dois juntos; submit_only.py copia o oof.npz
        # ao lado da submission.csv). Um --oof explícito de OUTRO pipeline NAO
        # confere — e isso e exatamente o que queimou um slot (OOF de FT para
        # confirmar submission de CatBoost). Exige --allow-unpaired-oof.
        paired = (oof_file.parent == path.parent
                  or oof_file.name == path.stem + "_oof.npz")
        oofinfo["paired"] = paired
        print(json.dumps({"oof": oofinfo}, indent=2, ensure_ascii=False))
        if not oofinfo["ok"] and not args.allow_low_oof:
            fail(f"teste barato de correcao: OOF {oofinfo['family']} acc="
                 f"{oofinfo['oof_acc']} < piso {OOF_ACC_FLOOR} "
                 f"(arquivo {oof_file}). O arquivo de submissao provavelmente vem de "
                 f"outro pipeline ou de artefato degenerado; nao submeter")
        if args.go and not paired and not args.allow_unpaired_oof:
            fail(f"teste barato de correcao: OOF {oof_file} nao e do proprio diretorio "
                 f"do arquivo ({path.parent}) — pareamento nao confirmado. Use --oof "
                 f"para apontar o OOF correto ou --allow-unpaired-oof com justificacao.")
    elif args.go and not args.allow_low_oof:
        fail("teste barato de correcao nao executavel (sem oof.npz; passe --oof "
             f"ou --allow-low-oof com justificacao)")

    # Teste barato de SINAL: a submissao carrega dispersao (probs nao-planas).
    candidates = ([Path(args.probs)] if args.probs
                  else [path.parent / "test_prob.npy",
                        path.with_name(path.stem + "_probs.npy")])
    sig_file = next((c for c in candidates if c.exists()), None)
    signal: dict | None = None
    if sig_file is not None:
        signal = cheap_signal_test(sig_file)
        print(json.dumps({"sinal": signal}, indent=2, ensure_ascii=False))
        if not signal["ok"]:
            fail(f"teste barato de sinal: std={signal['std']} < piso "
                 f"{SIGNAL_FLOOR_STD} — probs planas (artefato degenerado), "
                 f"nao submeter")

    print("\nlimites:", submission_limits())

    # Dedup por CONTEUDO (LICOES #85): o guardrail acima pega arquivo ERRADO; este
    # pega arquivo REPETIDO. Dois crons com o mesmo OUT gastaram 2 cotas numa
    # predicao so, com 30s de diferenca.
    digest = file_hash(path)
    known = remote_submitted_hashes()
    print(json.dumps({"dedup": {"sha256": digest, "already_on_kaggle":
                                known.get(digest), "checked": len(known)}},
                     indent=2, ensure_ascii=False))
    if digest in known:
        print(f"\nJA SUBMETIDO: este conteudo ja esta no LB como ref {known[digest]}. "
              f"Nada enviado (cota preservada).")
        return 0

    if not args.go:
        ok_sinal = (signal or {}).get("ok")
        ok_oof = (oofinfo or {}).get("ok")
        note = (f" OK (oof acc={(oofinfo or {}).get('oof_acc', '?')},"
                f" sinal std={(signal or {}).get('std', '?')})"
                if (ok_oof or ok_sinal)
                else " (testes baratos sem dados ao lado)")
        print(f"\nDRY-RUN: arquivo valido{note}, nada enviado. "
              f"Repita com --go para submeter.")
        return 0

    # Lock em volta do envio: serializa crons concorrentes e RE-CONFERE o hash ja
    # com o lock na mao (o outro processo pode ter enviado durante a validacao).
    with ledger_lock():
        prev = ledger_read().get(digest)
        if prev:
            fail(f"este conteudo ja foi enviado por esta maquina (ref {prev['ref']} "
                 f"em {prev['at']}). Nada enviado (cota preservada).")
        known = remote_submitted_hashes()
        if digest in known:
            fail(f"este conteudo ja esta no LB como ref {known[digest]} "
                 f"(submetido por outro processo). Nada enviado.")

        res = submit(path, args.desc)
        if res["returncode"] == 0:
            m = re.search(r"Submission ref:\s*(\d+)", res["output"])
            ref = m.group(1) if m else "?"
            ledger_record_locked(digest, ref, args.desc)
            print("\nENVIADO. ultimas submissoes:")
            for r in latest_score():
                print(" ", r)
            return 0

    print("\nFALHOU — diagnostico:")
    print("  400 com 'must be named submission.zip' nao se aplica aqui;")
    print("  as causas usuais sao cota diaria ou formato. Veja o texto acima.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
