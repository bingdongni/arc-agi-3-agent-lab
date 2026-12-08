import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
try:
    import nbformat
    have = True
except Exception as e:
    have = False
    print("nbformat not installed:", e)
for n in ("arc3-ctl", "arc3-k3", "arc3-k5", "arc3-em", "arc3-k3em"):
    p = rf"E:/Kaggle/arc3-oct6/variants/{n}/{n}.ipynb"
    nb = json.load(open(p, encoding="utf-8"))
    ids = [c.get("id") for c in nb["cells"]]
    dup = len(ids) - len(set(ids))
    meta = json.load(open(rf"E:/Kaggle/arc3-oct6/variants/{n}/kernel-metadata.json", encoding="utf-8"))
    msg = ""
    if have:
        try:
            nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
            msg = "nbformat valid"
        except Exception as e:
            msg = "nbformat INVALID: " + str(e)[:200]
    print(f"{n:10s} cells={len(nb['cells'])} dup_ids={dup} nbformat={nb['nbformat']}.{nb['nbformat_minor']} | "
          f"gpu={meta['machine_shape']} internet={meta['enable_internet']} private={meta['is_private']} | {msg}")
