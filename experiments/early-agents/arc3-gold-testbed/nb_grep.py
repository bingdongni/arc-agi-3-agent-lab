"""Print notebook cells containing any of the given substrings.

Usage: nb_grep.py <notebook.ipynb> <substr> [substr ...]
"""
import json
import sys

nb = json.load(open(sys.argv[1], encoding="utf-8"))
needles = sys.argv[2:]
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"])
    if any(n in s for n in needles):
        print(f"===== cell {i} ({c['cell_type']}) =====")
        print(s[:4000])
