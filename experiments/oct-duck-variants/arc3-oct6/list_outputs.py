import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from kaggle import api
api.authenticate()
ref = sys.argv[1]
owner, slug = ref.split("/")
tok = None; n = 0; rows = []
while True:
    r = api.kernels_list_files(owner, slug, page_token=tok) if tok else api.kernels_list_files(owner, slug)
    d = vars(r)
    files = d.get("_files") or d.get("files") or []
    for f in files:
        v = vars(f)
        rows.append((v.get("_name") or v.get("name"), v.get("_size") or v.get("size")))
    tok = d.get("_next_page_token") or d.get("next_page_token")
    n += 1
    if not tok or not files or n > 20: break
print("total output files:", len(rows))
for name, size in rows:
    low = name.lower()
    if not any(low.endswith(x) for x in ("_events.jsonl", "_viewer_data.json", "_requests.jsonl")):
        print(f"  {name}  {size}")
