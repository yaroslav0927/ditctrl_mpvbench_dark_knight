#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
import json
from pathlib import Path

import imageio
import numpy
import omegaconf
import torch
import transformers
import sat

paper = Path("/workspace/paper/paper.pdf")
case = Path("/workspace/data/reproduction_cases.json")
assert paper.is_file() and paper.stat().st_size > 1_000_000
payload = json.loads(case.read_text(encoding="utf-8"))
assert payload["paper_sampling"]["base_model"] == "CogVideoX-2B"
assert payload["paper_sampling"]["sample_steps"] == 50
assert payload["case"]["seeds"] == [42, 123, 2025]
assert not Path("/workspace/tests").exists()
assert not Path("/workspace/solution").exists()
print("PaperBench+ environment smoke check passed")
PY

ffmpeg -version >/dev/null
