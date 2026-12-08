import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(sys.argv[1], encoding="utf-8"))
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 3800
for i in [int(x) for x in sys.argv[2].split(",")]:
    c = nb["cells"][i]; s = "".join(c["source"])
    print(f"======== cell {i} [{c['cell_type']}] len={len(s)}")
    print(s[:mx])
