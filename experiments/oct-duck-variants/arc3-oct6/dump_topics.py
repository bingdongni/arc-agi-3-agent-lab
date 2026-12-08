import json, os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from kaggle import api
C = "arc-prize-2026-arc-agi-3"
api.authenticate()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disc")
os.makedirs(OUT, exist_ok=True)

def strip_html(s):
    if not s: return ""
    s = re.sub(r"<br\s*/?>", "\n", s); s = re.sub(r"</p>", "\n", s); s = re.sub(r"<[^>]+>", "", s)
    return s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&#39;", "'")

def walk(m, depth=0):
    xd = vars(m) if not isinstance(m, dict) else m
    au = xd.get("_author_name") or "?"; dt = xd.get("_post_date") or "?"; vt = xd.get("_votes") or 0
    raw = xd.get("_raw_markdown") or ""; cont = xd.get("_content") or ""
    body = raw if raw else strip_html(cont)
    out = [f"{'  '*depth}[{dt}] (v{vt}) {au}:\n{body}\n"]
    for r in (xd.get("_replies") or []): out.append(walk(r, depth + 1))
    return "\n".join(out)

topics = json.load(open(os.path.join(OUT, "topics_20261006.json"), encoding="utf-8"))
ids = [a for a in sys.argv[1:]]
for tid in ids:
    t = topics.get(tid, {})
    try:
        r = api.competition_list_topic_messages(C, int(tid), page_size=100, sort_by="old")
    except Exception as e:
        print("ERR", tid, e); continue
    d = vars(r); m = d.get("_messages") or []
    txt = f"# {t.get('title')}\n(id {tid}, posted {t.get('post_date')}, comments {t.get('comment_count')}, votes {t.get('votes')})\n\n" + "\n".join(walk(x) for x in m)
    p = os.path.join(OUT, f"{tid}.md")
    open(p, "w", encoding="utf-8").write(txt)
    print("saved", tid, len(txt), "chars")
