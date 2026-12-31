#!/usr/bin/env python3
"""Prepare the Qwen4-35B-A3B Compact .strata tier for the main `strata` engine.

Calls the same conversion chain setup.py uses (qwen4_main_prepare):
  qwen4_strata_to_gguf.py -> iq_pack.py -> qwen4_strata_pack_fix.py -> profile
  -> MTP runtime -> vision mmproj
"""
import sys
from pathlib import Path

REPO = Path("/home/cimatec/william.vianna/Strata")
sys.path.insert(0, str(REPO / "terminal"))

MODELS = Path("/home/cimatec/william.vianna/strata-deepseek-v100/models")
BUILD = "Compact"

import setup as S  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402

strata = MODELS / F.MODEL_FILES[BUILD]
ple = MODELS / F.PLE_FILES["Q4"]
mtp = MODELS / F.MTP_FILE
vision = MODELS / F.VISION_FILE

for p in (strata, ple, mtp, vision):
    if not p.is_file():
        raise SystemExit(f"missing: {p}")

tok = {name: MODELS / "tokenizer" / name for name in F.TOKENIZER_FILES}
for name, p in tok.items():
    if not p.is_file():
        raise SystemExit(f"missing tokenizer file: {p}")

paths = F.main_paths(MODELS, BUILD)
print("conversion dir:", paths["dir"], flush=True)

res = S.qwen4_main_prepare(paths, strata, ple, tok, mtp, vision, build=BUILD)
print("result:", res, flush=True)
if not res.get("ok"):
    raise SystemExit(1)
print("gguf:", paths["gguf"], paths["gguf"].stat().st_size)
print("pack:", paths["pack"])
print("profile:", paths["profile"], paths["profile"].is_file())
print("mtp_rt:", paths["mtp_rt"], (paths["mtp_rt"] / "dense.bin").is_file())
print("mmproj:", paths["mmproj"], paths["mmproj"].is_file())
