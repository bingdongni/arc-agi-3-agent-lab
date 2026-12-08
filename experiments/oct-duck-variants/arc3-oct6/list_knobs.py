import re, json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = r"E:/Kaggle/.research/20261003/daniel_agent_source.py"
NB = r"E:/Kaggle/gold26/notebook-base/arc3-base-dfranzen.ipynb"

src = open(SRC, encoding="utf-8").read()
pat = re.compile(r"""_get_env_(bool|int|float|str)\(\s*["']((?:ARC3|LOCAL_ANALYZER|MULTIMODAL|TAAF)[A-Z0-9_]*)["']\s*,\s*([^)]*?)\)""")
found = {}
for m in pat.finditer(src):
    found.setdefault(m.group(2), (m.group(1), m.group(3).strip()))
print("declared env knobs in tool_agent.py:", len(found))

nb = json.load(open(NB, encoding="utf-8"))
s4 = "".join(nb["cells"][4]["source"])
setv = dict(re.findall(r"""['"]((?:ARC3|LOCAL_ANALYZER|MULTIMODAL|TAAF)[A-Z0-9_]*)['"]\s*:\s*['"]?([^'",\n]*)""", s4))
print("knobs SET in notebook setup_env (cell 4):", len(setv))
for k, v in sorted(setv.items()):
    print(f"   SET {k} = {v}")
print()
print("knobs left at code default (name: type, default):")
for k, (t, d) in sorted(found.items()):
    if k not in setv:
        print(f"   {k}: {t}, {d[:70]}")
