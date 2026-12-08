import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = sys.argv[1]; maxc = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
mode = sys.argv[3] if len(sys.argv) > 3 else "md+out"
nb = json.load(open(p, encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if c["cell_type"] == "markdown":
        print(f"\n--- [md {i}] ---\n{src[:maxc]}")
    elif c["cell_type"] == "code":
        if "code" in mode:
            print(f"\n--- [code {i}] ---\n{src[:maxc]}")
        if "out" in mode:
            outs = []
            for o in c.get("outputs", []):
                if "text" in o: outs.append("".join(o["text"]))
                elif "data" in o and "text/plain" in o["data"]: outs.append("".join(o["data"]["text/plain"]))
            t = "\n".join(outs)
            if t.strip():
                print(f"\n--- [out {i}] ---\n{t[:maxc]}")
