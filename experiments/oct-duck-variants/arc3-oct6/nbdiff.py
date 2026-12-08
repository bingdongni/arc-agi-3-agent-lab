import json, sys, difflib, hashlib
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
base = json.load(open(sys.argv[1], encoding="utf-8"))
other = json.load(open(sys.argv[2], encoding="utf-8"))
maxlines = int(sys.argv[3]) if len(sys.argv) > 3 else 60
def cells(nb): return ["".join(c.get("source", [])) for c in nb["cells"]]
a, b = cells(base), cells(other)
ha = {hashlib.md5(x.encode()).hexdigest(): i for i, x in enumerate(a)}
print(f"base cells={len(a)} other cells={len(b)}")
shown = 0
for j, x in enumerate(b):
    h = hashlib.md5(x.encode()).hexdigest()
    if h in ha: continue
    # find most similar base cell
    best, bi = 0, -1
    for i, y in enumerate(a):
        r = difflib.SequenceMatcher(None, y[:4000], x[:4000]).quick_ratio()
        if r > best: best, bi = r, i
    print(f"\n##### other cell {j} ({other['cells'][j]['cell_type']}, {len(x)} chars) most-similar base cell {bi} (quick_ratio={best:.2f})")
    if best > 0.6 and bi >= 0:
        d = list(difflib.unified_diff(a[bi].splitlines(), x.splitlines(), lineterm="", n=0))
        for line in d[:maxlines]: print(line[:220])
        if len(d) > maxlines: print(f"... ({len(d)-maxlines} more diff lines)")
    else:
        for line in x.splitlines()[:maxlines]: print(line[:220])
        if len(x.splitlines()) > maxlines: print("... (truncated)")
