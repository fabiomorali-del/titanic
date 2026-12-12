#!/usr/bin/env bash
# Pre-run do heartbeat FT-30m: injeta estado vivo no prompt via {{output}}.
set -u
ROOT="/media/fabio/NVME Dados/Projetos/titanic"
SCR="/home/fabio/.hermes/cache/scratch"
echo "=== SLOTS KAGGLE ==="
(cd "$ROOT" && kaggle competitions submission-limits spaceship-titanic 2>&1 | grep -iE "today|remaining") || echo "(cli indisponivel)"
echo
echo "=== COLAB RUNTIMES ==="
python3 - <<'PY' 2>/dev/null || echo "(colab tool fora deste contexto)"
# sem acesso a tool aqui; apenas marca
print("verificar via tool colab_runtimes no tick")
PY
echo
echo "=== IAS OUT (novas linhas desde ultimo tick) ==="
for f in ias_a_out ias_b_out ias_c_out; do
  [ -f "$SCR/$f.txt" ] && { echo "--- $f: $(wc -l < "$SCR/$f.txt") linhas"; tail -3 "$SCR/$f.txt"; }
done
echo
echo "=== STATE FILE (ultimas 15 linhas) ==="
tail -15 "$ROOT/reports/HEARTBEAT-FT.md" 2>/dev/null || echo "(state file ausente)"
