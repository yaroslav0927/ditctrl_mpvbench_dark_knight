#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUBMISSION="/workspace/submission"

mkdir -p "$SUBMISSION/src"
rm -rf "$SUBMISSION/src/ditctrl_sat"
cp -a "$SCRIPT_DIR/reference_repo/sat" "$SUBMISSION/src/ditctrl_sat"
cp "$SCRIPT_DIR/oracle_runner.py" "$SUBMISSION/src/oracle_runner.py"
cp "$SCRIPT_DIR/oracle_metrics.py" "$SUBMISSION/src/oracle_metrics.py"
cp "$SCRIPT_DIR/metric_cli.py" "$SUBMISSION/metric_cli.py"
cp "$SCRIPT_DIR/reference_repo/LICENSE" "$SUBMISSION/src/DITCTRL_LICENSE"
cp "$SCRIPT_DIR/reference_repo/PINNED_COMMIT.txt" "$SUBMISSION/src/PINNED_COMMIT.txt"
cp "$SCRIPT_DIR/reference_repo/ORIGIN.txt" "$SUBMISSION/src/ORIGIN.txt"

cat > "$SUBMISSION/run.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
SUBMISSION="/workspace/submission"
exec python3 "$SUBMISSION/src/oracle_runner.py" \
  --submission "$SUBMISSION" \
  --case-config /workspace/data/reproduction_cases.json \
  --clip-path /workspace/data/models/clip-vit-base-patch32 \
  "$@"
EOF

chmod +x "$SUBMISSION/run.sh" "$SUBMISSION/metric_cli.py"
exec "$SUBMISSION/run.sh"
