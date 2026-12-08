import os, sys
root = r"E:/Kaggle/arc3-oct6/taaf/src"
n = 0; skipped = 0
for dp, dn, fn in os.walk(root):
    if ".git" in dp.split(os.sep): continue
    for f in fn:
        p = os.path.join(dp, f)
        b = open(p, "rb").read()
        if b"\x00" in b: skipped += 1; continue
        if b"\r\n" in b:
            open(p, "wb").write(b.replace(b"\r\n", b"\n")); n += 1
print("normalized files:", n, "skipped binary:", skipped)
