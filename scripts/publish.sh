#!/usr/bin/env bash
# Publica o aprendizado validado no GitHub (regra permanente do repo).
#
# Uso: ./scripts/publish.sh ["mensagem do commit"]
#
# Falha alto e cedo: sem check da submissao, sem remote ou sem gh autenticado,
# nada e commitado nem empurrado.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== check da submissao"
.venv/bin/python src/predict.py --check

echo "== remote"
if ! git remote get-url origin >/dev/null 2>&1; then
    cat >&2 <<'MSG'
sem remote 'origin'.
  gh auth login
  gh repo create <nome> --private --source . --remote origin --push
MSG
    exit 1
fi

echo "== autenticacao"
if ! gh auth status >/dev/null 2>&1; then
    echo "gh nao autenticado: rode 'gh auth login'" >&2
    exit 1
fi

echo "== estado"
git status --porcelain

if [ -n "$(git status --porcelain)" ]; then
    msg="${1:-chore: publica aprendizado validado}"
    git add -A
    git commit -m "$msg"
else
    echo "nada para commitar"
fi

echo "== push"
git push -u origin HEAD
git log --oneline -1
