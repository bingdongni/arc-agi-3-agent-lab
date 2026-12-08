import json, sys, difflib, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = r"E:/Kaggle/gold26/notebook-base/arc3-base-dfranzen.ipynb"
base = json.load(open(BASE, encoding="utf-8"))
bc = ["".join(c["source"]) for c in base["cells"]]

def parseable(src):
    # neutralise IPython magics / shell escapes so ast can check the python body
    lines = []
    for ln in src.splitlines():
        if ln.startswith("%%") or ln.lstrip().startswith("!") or ln.lstrip().startswith("%"):
            lines.append("pass  # magic")
        else:
            lines.append(ln)
    import ast
    ast.parse("\n".join(lines))

for name in sys.argv[1:]:
    p = rf"E:/Kaggle/arc3-oct6/variants/{name}/{name}.ipynb"
    nb = json.load(open(p, encoding="utf-8"))
    vc = ["".join(c["source"]) for c in nb["cells"]]
    n_extra = len(vc) - len(bc)
    print(f"\n######## {name}: cells {len(vc)} (base {len(bc)}, +{n_extra})")
    # align: extra cells (if any) sit at index 3..3+n_extra-1
    mapping = []
    for k in range(len(vc)):
        if n_extra and 3 <= k < 3 + n_extra: mapping.append((k, None))
        else: mapping.append((k, k - n_extra if k >= 3 + n_extra else k))
    for k, bk in mapping:
        if bk is None:
            print(f"  [new cell {k}] {vc[k].splitlines()[0][:80]}  ({len(vc[k])} chars)")
            continue
        if vc[k] != bc[bk]:
            d = [l for l in difflib.unified_diff(bc[bk].splitlines(), vc[k].splitlines(), lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
            print(f"  [cell {k} != base {bk}] {len(d)} changed lines")
            for l in d[:14]: print("     ", l[:170])
    # syntax check of every code cell that differs (and the new ones)
    for k, bk in mapping:
        if nb["cells"][k]["cell_type"] != "code": continue
        if bk is None or vc[k] != bc[bk]:
            src = vc[k]
            if src.startswith("%%writefile"):
                continue
            parseable(src)
            print(f"  syntax OK: cell {k}")
    # competition branch identical
    m = lambda s: re.search(r"if TRUE_SUBMISSION:  # overrides for contest run\n(?:    .*\n)+", s).group(0)
    i16v = next(k for k, c in enumerate(vc) if "demo_excluded_games" in c and "bm.solver" in c)
    i16b = next(k for k, c in enumerate(bc) if "demo_excluded_games" in c and "bm.solver" in c)
    assert m(vc[i16v]) == m(bc[i16b]); print("  competition branch byte-identical: OK")
