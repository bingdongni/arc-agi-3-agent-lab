"""Read-only descriptive coverage audit. No policy or private-score estimate."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'source'))
from component_evidence_research import novel_mask_shifts
from inference.agent.action_evidence import describe_effect
from inference.evidence_memory import decode_frame


def main():
    started = time.perf_counter()
    root = Path('D:/Kaggle/arc3-evidence-m2-v1/db-v3-all/artifacts')
    files = sorted(root.glob('*.sqlite'))
    assert len(files) == 100
    expected = {row['filename']:row['sha256'] for row in json.loads(
        Path('reports/observed-transition-audit-20261030.json').read_text(encoding='utf-8'))['sessions']}
    total = Counter()
    sessions = []
    for i,path in enumerate(files):
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as con:
            con.execute('PRAGMA query_only=ON')

            @lru_cache(maxsize=128)
            def frame(digest):
                row = con.execute('SELECT width,height,payload FROM frames WHERE hash=?',(digest,)).fetchone()
                assert row is not None
                return decode_frame(row[2],width=row[0],height=row[1],expected_hash=digest)

            counts = Counter()
            for before_hash,after_hash in con.execute('''SELECT before_hash,after_hash FROM transitions
                    WHERE action IS NOT NULL AND UPPER(action)<>'RESET' AND automatic=0
                    AND before_hash IS NOT NULL AND level_before=level_after
                    AND status_before='NOT_FINISHED' AND status_after='NOT_FINISHED' '''):
                before,after = frame(before_hash),frame(after_hash)
                text,feature = describe_effect(before,after)
                whole = feature[0]=='changed' and any(t[3] is not None for t in feature[2])
                shifts = novel_mask_shifts(before,after,feature)
                counts['transitions'] += 1
                counts['whole_color_translation_transitions'] += bool(whole)
                counts['new_mask_correspondence_transitions'] += bool(shifts)
                counts['mask_correspondences'] += len(shifts)
                for shift in shifts:
                    dy,dx = shift.delta
                    # Independently check the absolute pixel correspondence,
                    # not just equality of the normalized-shape lookup key.
                    assert {(r+dy,c+dx) for r,c in shift.before.points} == shift.after.points
                    assert all(before[r][c]==shift.before.color for r,c in shift.before.points)
                    assert all(after[r][c]==shift.after.color for r,c in shift.after.points)
                    counts['exact_correspondences_checked'] += 1
            total.update(counts)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == expected[path.name], 'Archive changed since the independent data-quality audit'
            sessions.append({'file':path.name,'sha256':digest,**counts})
            frame.cache_clear()
        if (i+1)%20==0:
            print(json.dumps({'files':i+1,'elapsed_s':time.perf_counter()-started,'counts':dict(total)}),flush=True)
    assert 10000 < total['transitions'] <= 18937
    result = {'kind':'descriptive_public_archive_mask_coverage_not_a_policy_score',
              'prototype_sha256':hashlib.sha256(Path('component_evidence_research.py').read_bytes()).hexdigest(),
              'files':len(files),'elapsed_seconds':time.perf_counter()-started,
              'counts':dict(total),'sessions':sessions,
              'fixed_design':{'connectivity':4,'maximum_mask_area':64,'matching':'unique same color and exact mask in both frames'},
              'limitations':['public historical trajectories only','no counterfactual or causal policy evaluation',
                             'mask correspondence does not prove object identity or action causality',
                             'prototype is not in the production source archive']}
    output = Path('reports/component-evidence-audit-20261031.json')
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='sessions'},indent=2))


if __name__=='__main__':
    main()
