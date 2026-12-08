import json
from pathlib import Path

s = json.loads(Path(r"E:\Kaggle\duck-gold\gold-baseline-dataset\stage\setup_commands.json").read_text(encoding="utf-8"))[0]
for key in ["LOCAL_ANALYZER_MAX_OUTPUT", "LOCAL_ANALYZER_ENABLE_THINKING"]:
    idx = s.find(f"'{key}'")
    print(s[idx:idx + 60])
print("---")
# also check the notebook copy if referenced
print("occurrences of ENABLE_THINKING remapped:", s.count("ENABLE_THINKING"))