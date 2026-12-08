import copy

import pytest

from analyze_mask_probe import analyze,ORDER


def fixture():
    return {'state':'COMPLETE','records':[{
        'arm':arm,'state':'PASS','policy_budget_seconds':5400,'mask_counts':{'augmented':30},
        'games':[{'game_id':str(g),'score':30 if arm.startswith('masks') else 20} for g in range(25)]
    } for arm in ORDER]}


def test_public_analysis_uses_matched_games_and_correct_score_units():
    result=analyze(fixture(),bootstrap_samples=200)
    assert result['control_mean']==20 and result['masks_mean']==30
    assert result['difference_percentage_points']==10
    assert result['game_cluster_bootstrap_95_percent_interval']==[10,10]
    assert result['replicate_pair_differences']==[10,10]
    assert result['games_improved']==25 and result['games_worse']==0


def test_missing_or_duplicated_games_cannot_be_silently_joined():
    data=fixture();data['records'][1]['games'][1]['game_id']='0'
    with pytest.raises(RuntimeError,match='distinct games'):
        analyze(data,bootstrap_samples=100)


def test_partial_experiment_does_not_produce_an_uplift_report():
    data=fixture();data['state']='RUNNING';data['records']=data['records'][:1]
    with pytest.raises(RuntimeError,match='all four completed'):
        analyze(data,bootstrap_samples=100)
