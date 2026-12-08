import json
from pathlib import Path
lb_raw=Path(r'D:\Kaggle\arc3-research-20261030\leaderboard_top250.json').read_text(encoding='utf-8-sig')
lb=json.loads(lb_raw[lb_raw.index('['):])
for i,r in enumerate(lb,1):
    if i<=30 or i in (100,200,248):
        print(f"LB {i}: {r.get('teamName')} | {r.get('score')} | {r.get('submissionDate')}")
kr_raw=Path(r'D:\Kaggle\arc3-research-20261030\kernels_score_sorted.json').read_text(encoding='utf-8-sig')
kr=json.loads(kr_raw[kr_raw.index('['):])
for i,r in enumerate(kr,1):
    if i<=35:
        print(f"K {i}: {r.get('ref')} | {r.get('title')} | votes={r.get('totalVotes')} | last={r.get('lastRunTime')}")
