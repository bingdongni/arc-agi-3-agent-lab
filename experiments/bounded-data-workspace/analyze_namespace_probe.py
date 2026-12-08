"""Fail-closed public paired analysis; conditional intervals are not private evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from namespace_probe import ARM_ORDER, PAIR_ORDER, ARM_SECONDS

SPARSE_COUNTER_CONTROLLER_SHA256 = '7e63ef85ff69c2ec18710625983266b212875be17c4dea4834cb73c940504689'


def analyze(summary, sealed):
    if (summary.get('kind') != 'isolated_process_public_data_workspace_comparison_not_private_score'
            or summary.get('state') != 'COMPLETE' or summary.get('order') != list(ARM_ORDER)
            or sealed.get('order') != list(ARM_ORDER)
            or sealed.get('arm_policy_seconds') != ARM_SECONDS
            or sealed.get('pairs') != [list(p) for p in PAIR_ORDER]):
        raise ValueError('Incomplete or mismatched six-arm experiment')
    for key in ('source_archive_sha256','controller_sha256'):
        if summary.get(key) != sealed.get(key) or not sealed.get(key):
            raise ValueError('Unmatched experiment hash: '+key)
    records = summary.get('records', [])
    if len(records) != 6 or [r.get('arm') for r in records] != list(ARM_ORDER):
        raise ValueError('Missing, duplicated or out-of-order experimental arms')
    by_arm, game_ids, totals, metrics = {}, None, None, {}
    for record in records:
        arm = record['arm']
        enabled = arm.startswith('data_')
        if (record.get('state') != 'PASS' or record.get('enabled') is not enabled
                or record.get('policy_budget_seconds') != ARM_SECONDS):
            raise ValueError('Failed or differently budgeted arm: '+arm)
        games = record.get('games', [])
        ids = [r.get('game_id') for r in games]
        if len(ids) != 25 or len(set(ids)) != 25 or not all(isinstance(g,str) and g for g in ids):
            raise ValueError('Expected 25 distinct game ids')
        if game_ids is None:
            game_ids = sorted(ids)
        if sorted(ids) != game_ids:
            raise ValueError('Unmatched games across arms')
        rows = {g['game_id']:g for g in games}
        total_map = {}
        for g in games:
            for key in ('score','levels','total_levels','actions','non_reset_actions','recorded_generated_tokens'):
                if type(g.get(key)) not in (float,int) or not math.isfinite(g[key]):
                    raise ValueError('Missing/nonfinite game measurement: '+key)
            if (not 0 <= g['score'] <= 100 or type(g['levels']) is not int
                    or type(g['total_levels']) is not int or not 0 <= g['levels'] <= g['total_levels']
                    or g['total_levels'] <= 0 or not 0 < g['non_reset_actions'] <= g['actions']
                    or g['recorded_generated_tokens'] < 0
                    or g['state'] not in ('won','cancelled','gave_up')
                    or 'error:' in str(g.get('solver_note') or '')
                    or 'analyzer failed' in str(g.get('solver_note') or '')):
                raise ValueError('Invalid game/action/error evidence')
            total_map[g['game_id']] = g['total_levels']
        if totals is None:
            totals = total_map
        if totals != total_map:
            raise ValueError('Different level counts across arms')
        values = np.array([rows[g]['score'] for g in game_ids],dtype=float)
        if (type(record.get('mean_public_score')) not in (float,int)
                or not math.isfinite(record['mean_public_score'])
                or abs(float(values.mean())-record['mean_public_score']) > 1e-8):
            raise ValueError('Reported mean disagrees with game rows')
        raw_counts = record.get('workspace_counts',{})
        if not isinstance(raw_counts, dict):
            raise ValueError('Invalid workspace counters')
        counts = dict(raw_counts)
        counter_encoding = {}
        if 'namespace_internal_errors' not in counts:
            # The sealed child uses collections.Counter, increments this key
            # only on an error and serializes dict(counts). Counter.__missing__
            # returns zero without inserting a key, including in its PASS test.
            # Interpret this one sparse field only for that exact serializer;
            # all always-written counters remain mandatory. Preserve raw output.
            if sealed['controller_sha256'] != SPARSE_COUNTER_CONTROLLER_SHA256:
                raise ValueError('Unknown serializer for omitted namespace error counter')
            counts['namespace_internal_errors'] = 0
            counter_encoding['namespace_internal_errors'] = 'implicit_zero_from_sealed_sparse_counter'
        expected_source={key:sealed['source_files'][key] for key in (
            'inference/agent/tool_agent.py','inference/agent/python_tool_sandbox.py','inference/utils/retained_data.py')}
        if record.get('loaded_source_sha256')!=expected_source:
            raise ValueError('Actual imported source does not match sealed archive')
        required = ('agents','feature_flag_mismatch','feature_prompt_mismatch','python_calls','namespace_internal_errors')
        if any(type(counts.get(k)) is not int or counts[k] < 0 for k in required):
            raise ValueError('Missing feature counters')
        if (counts['agents'] != 25 or counts['feature_flag_mismatch'] or counts['feature_prompt_mismatch']
                or counts['namespace_internal_errors'] or counts['python_calls'] <= 0):
            raise ValueError('Feature delivery or implementation error')
        if enabled and not (counts.get('workspace_payloads',0) > 0 and counts.get('calls_retaining_names',0) > 0):
            raise ValueError('Enabled data workspace was not delivered')
        if not enabled and counts.get('workspace_payloads',0) != 0:
            raise ValueError('Control arm has data workspace payloads')
        by_arm[arm] = rows
        metrics[arm] = {'score':float(values.mean()),
            **{key:sum(g[key] for g in games) for key in ('levels','total_levels','actions','non_reset_actions','recorded_generated_tokens')},
            'wins':sum(g['state']=='won' for g in games), 'workspace_counts':counts,
            'counter_encoding':counter_encoding,
            'python_error_counts':record.get('python_error_counts',{}),
            'drop_reasons':record.get('drop_reasons',{}),'elapsed_seconds':record.get('elapsed_seconds')}
    per_game = []
    for game in game_ids:
        a = [by_arm[x][game]['score'] for x,_ in PAIR_ORDER]
        b = [by_arm[y][game]['score'] for _,y in PAIR_ORDER]
        per_game.append({'game_id':game,'control_mean':float(np.mean(a)),
                         'data_mean':float(np.mean(b)),'difference':float(np.mean(b)-np.mean(a))})
    differences = np.array([r['difference'] for r in per_game])
    rng = np.random.default_rng(20261101)
    draws = differences[rng.integers(0,25,size=(20000,25))].mean(axis=1)
    interval = [float(x) for x in np.quantile(draws,[.025,.975])]
    pairs = [{'control':a,'data':b,'score_difference':metrics[b]['score']-metrics[a]['score'],
              **{key+'_difference':metrics[b][key]-metrics[a][key] for key in
                 ('levels','actions','non_reset_actions','recorded_generated_tokens','wins')}} for a,b in PAIR_ORDER]
    gain = float(differences.mean())
    screen = gain >= 3 and interval[0] > 0 and all(p['score_difference'] > 0 for p in pairs)
    return {'kind':'conditional_public_data_workspace_analysis_not_private_score',
        'source_archive_sha256':sealed['source_archive_sha256'],'controller_sha256':sealed['controller_sha256'],
        'arms':metrics,'pairs':pairs,'per_game':per_game,
        'control_mean':float(np.mean([metrics[a]['score'] for a,_ in PAIR_ORDER])),
        'data_mean':float(np.mean([metrics[b]['score'] for _,b in PAIR_ORDER])),
        'mean_difference':gain,'conditional_game_cluster_95_interval':interval,
        'bootstrap_seed':20261101,'bootstrap_draws':20000,
        'games_improved':int(sum(differences>0)),'games_worsened':int(sum(differences<0)),
        'games_tied':int(sum(differences==0)),'median_difference':float(np.median(differences)),
        'preregistered_public_screen_passed':bool(screen),
        'automatic_merge_or_submission_authorized':False,
        'limitations':summary['limitations']+[
            'Bootstrap clusters games and conditions on these six completed runs, not a population of runs.',
            'Public environment tuning/selection bias and different private games are not covered.',
            'Passing the screen requires independent artifact/qualification review and explicit user approval before submission.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('--build',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    result=analyze(json.loads(args.summary.read_text(encoding='utf-8')),
                   json.loads(args.build.read_text(encoding='utf-8')))
    result['summary_sha256']=hashlib.sha256(args.summary.read_bytes()).hexdigest()
    result['sealed_build_sha256']=hashlib.sha256(args.build.read_bytes()).hexdigest()
    from build import write_stable_json
    write_stable_json(args.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('arms','pairs','per_game')},indent=2))


if __name__=='__main__':main()
