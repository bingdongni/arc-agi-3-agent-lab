"""Paired public-game analysis; no private-score or formal-qualification claim."""
import argparse
import json
import math
import random
from pathlib import Path

ORDER=('control_1','masks_1','masks_2','control_2')


def analyze(summary, *, bootstrap_samples=20000):
    records=summary.get('records',[])
    if summary.get('state')!='COMPLETE' or tuple(r.get('arm') for r in records)!=ORDER:
        raise RuntimeError('Need all four completed counterbalanced arms')
    maps={}
    for record in records:
        if record.get('state')!='PASS' or record.get('policy_budget_seconds')!=5400:
            raise RuntimeError('Arm did not pass or has a different budget')
        rows=record['games'];mapping={r['game_id']:r for r in rows}
        if len(rows)!=25 or len(mapping)!=25:raise RuntimeError('Expected 25 distinct games per arm')
        if any(not isinstance(r['score'],(int,float)) or not math.isfinite(r['score'])
               or not 0<=r['score']<=100 for r in rows):
            raise RuntimeError('Non-finite or out-of-range public score')
        if record['arm'].startswith('masks') and record['mask_counts']['augmented']<=0:
            raise RuntimeError('Treatment was not actually used')
        maps[record['arm']]=mapping
    ids=sorted(maps[ORDER[0]])
    if any(set(m)!=set(ids) for m in maps.values()):raise RuntimeError('Game identity mismatch between arms')
    score=lambda arm,g:maps[arm][g]['score']
    deltas=[(score('masks_1',g)+score('masks_2',g)-score('control_1',g)-score('control_2',g))/2 for g in ids]
    pair_deltas=[sum(score(b,g)-score(a,g) for g in ids)/25
                 for a,b in [('control_1','masks_1'),('control_2','masks_2')]]
    rng=random.Random(20261031)
    draws=sorted(sum(rng.choice(deltas) for _ in ids)/25 for _ in range(bootstrap_samples))
    interval=[draws[int(.025*(len(draws)-1))],draws[int(.975*(len(draws)-1))]]
    control=sum(score(a,g) for a in ('control_1','control_2') for g in ids)/50
    treatment=sum(score(a,g) for a in ('masks_1','masks_2') for g in ids)/50
    return {'kind':'paired_public_feature_analysis_not_private_score',
        'control_mean':control,'masks_mean':treatment,'difference_percentage_points':sum(deltas)/25,
        'game_cluster_bootstrap_95_percent_interval':interval,'replicate_pair_differences':pair_deltas,
        'games_improved':sum(d>0 for d in deltas),'games_worse':sum(d<0 for d in deltas),
        'promising_for_further_validation':interval[0]>0 and min(pair_deltas)>0,
        'by_game':[{'game_id':g,'difference':d} for g,d in zip(ids,deltas)],
        'limitations':['conditional game resampling, not full run/scheduler uncertainty',
            'only two repetitions per arm','equal wall time, not equal generated tokens',
            'public games only; not a private-score, medal or submission-qualification estimate']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(json.loads(args.summary.read_text(encoding='utf-8')))
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='by_game'},indent=2))
