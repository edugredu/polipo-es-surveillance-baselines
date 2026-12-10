#!/bin/bash
# Verifies that the code of every system matches its recorded hash before the test run.
set -euo pipefail
cd "$(dirname "$0")/../.."
fail=0
check() { local f=$1 want=$2; got=$(sha256sum "$f" | cut -c1-${#want}); if [ "$got" != "$want" ]; then echo "MISMATCH $f"; fail=1; else echo "ok $f"; fi; }
check systems/B0_rules/rules.py bc3be7792374011c29127a0e92404609635b1dbb96acbfbfbb2a69041a2d7027
while read -r h f; do check "$f" "$h"; done < <(grep -v "evaluate.py" systems/B1_encoder_cls/prereg_hashes_2026-12-02.txt)
while read -r h f; do check "$f" "$h"; done < systems/B2_llm_direct/prereg_hashes_2026-12-04.txt
[ $fail -eq 0 ] && echo "all frozen" || { echo "STOP: code changed since freezing"; exit 1; }
