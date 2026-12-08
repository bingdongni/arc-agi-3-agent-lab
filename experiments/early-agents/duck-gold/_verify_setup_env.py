import json
from pathlib import Path

cmds = json.loads(Path(r"E:\Kaggle\duck-gold\gold-baseline-dataset\stage\setup_commands.json").read_text(encoding="utf-8"))
s = cmds[0]
checks = {
    "MAX_OUTPUT 6144": "'LOCAL_ANALYZER_MAX_OUTPUT': '6144'" in s,
    "ENABLE_THINKING false": "'LOCAL_ANALYZER_ENABLE_THINKING': 'false'" in s,
    "TOOL_STEPS 6": "'LOCAL_ANALYZER_TOOL_STEPS': '6'" in s,
    "NGRAM_SPEC default 0": "'ARC_GOLD_NGRAM_SPEC', '0'" in s,
    "P_LAYER 1": "'ARC_GOLD_P_LAYER', '1'" in s,
    "CATS_ES 1": "'ARC_GOLD_D11_CATS_ES', '1'" in s,
    "JSON valid list": isinstance(cmds, list) and all(isinstance(c, str) for c in cmds),
}
for k, v in checks.items():
    print(f"{k}: {v}")
assert all(checks.values()), "SOME CHECK FAILED"
print("ALL CHECKS PASSED")