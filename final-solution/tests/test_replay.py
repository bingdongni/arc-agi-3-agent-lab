import json
import sqlite3
from pathlib import Path

import replay
import pytest
from io import StringIO


def _db(path: Path, game='g1', pass_index=2):
    db = path / f'{game}_p{pass_index}_tool_runtime_state.evidence.sqlite'
    con = sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE transitions (
      id INTEGER PRIMARY KEY, action TEXT, action_data TEXT, action_num INTEGER,
      automatic INTEGER, level_before INTEGER, level_after INTEGER,
      attempt_before INTEGER, attempt_after INTEGER, status_before TEXT,
      status_after TEXT, available_actions TEXT, before_hash TEXT,
      after_hash TEXT, diff TEXT, created_ns INTEGER
    );
    CREATE TABLE frames (hash TEXT PRIMARY KEY, width INTEGER, height INTEGER, payload BLOB);
    CREATE TABLE occurrences (transition_id INTEGER, channel TEXT, ordinal INTEGER, frame_hash TEXT);
    CREATE TABLE events (id INTEGER PRIMARY KEY, kind TEXT, payload TEXT, created_ns INTEGER);
    """)
    con.execute("INSERT INTO transitions VALUES (1,NULL,NULL,0,1,1,1,0,0,'NOT_FINISHED','NOT_FINISHED','[]',NULL,'h','{}',1)")
    con.execute("INSERT INTO transitions VALUES (2,'ACTION1','{}',1,0,1,2,0,0,'NOT_FINISHED','LEVEL_COMPLETE','[]','h','h2','{}',2)")
    con.execute("INSERT INTO transitions VALUES (3,'RESET','{}',0,1,2,1,0,1,'LEVEL_COMPLETE','NOT_FINISHED','[]','h2','h3','{}',3)")
    con.execute("INSERT INTO transitions VALUES (4,'ACTION2','{}',1,0,1,1,1,1,'NOT_FINISHED','GAVE_UP','[]','h3','h4','{}',4)")
    for h, b in [('h',b'0'),('h2',b'1'),('h3',b'2'),('h4',b'3')]: con.execute("INSERT INTO frames VALUES (?,?,?,?)", (h,1,1,b))
    con.execute("INSERT INTO occurrences VALUES (1,'initial',0,'h')")
    con.execute("INSERT INTO occurrences VALUES (2,'response',0,'h2')")
    con.execute("INSERT INTO events VALUES (1,'failure','{}',1)")
    con.commit(); con.close()
    return db


def test_json_array_and_stream_finished_records_keep_game_only_identity(tmp_path):
    line = '[finished] g1 state=won level=2/3 score=0.00 actions=7 tokens=10 per-level=1/2,2/3'
    p = tmp_path / 'log.json'
    p.write_text(json.dumps([{'stream_name':'stdout','time':1.5,'data':line+'\n'}]), encoding='utf-8')
    records = list(replay.iter_finished_records(p))
    assert records[0].game_id == 'g1'
    assert records[0].pass_index is None
    assert records[0].score == 0.0
    assert 'counterfactual' in replay.COUNTERFACTUAL_LIMITATION.lower()


def test_json_stream_objects_are_incremental(tmp_path):
    p = tmp_path / 'stream.ndjson'
    p.write_text('\n'.join(json.dumps({'stream_name':'stdout','time':i,'data':f'[finished] g{i} state=gave_up level=0/1 score=0 actions=1'}) for i in range(2)), encoding='utf-8')
    assert [r.game_id for r in replay.iter_finished_records(p)] == ['g0','g1']


@pytest.mark.parametrize('payload', ['[', '[{"x":1}'])
def test_truncated_json_array_is_rejected(payload, tmp_path):
    p = tmp_path / 'truncated.json'
    p.write_text(payload, encoding='utf-8')
    with pytest.raises(ValueError, match='truncated JSON array'):
        list(replay.iter_log_objects(p))


@pytest.mark.parametrize('payload', ['[] {}', '[{"x":1}] []'])
def test_json_array_rejects_trailing_values(payload):
    with pytest.raises(ValueError, match='trailing content'):
        list(replay.iter_log_objects(__import__('io').StringIO(payload)))


@pytest.mark.parametrize('payload', ['[1,,2]', '[,{}]', '[1,]', '[{},,{}]'])
def test_json_array_rejects_invalid_comma_grammar(payload):
    with pytest.raises(ValueError, match='JSON array'):
        list(replay.iter_log_objects(__import__('io').StringIO(payload)))


def test_json_array_accepts_multiple_values_across_chunks():
    values = list(replay._iter_json_values(StringIO('[{},{}]'), chunk_size=2))
    assert values == [{}, {}]


def test_sqlite_summary_uses_filename_identity_and_counts(tmp_path):
    db = _db(tmp_path)
    summary = replay.inspect_sqlite(db)
    assert summary.identity.game_id == 'g1'
    assert summary.identity.pass_index == 2
    assert summary.counts['transitions'] == 4
    assert summary.counts['actions'] == 2
    assert summary.status_counts['GAVE_UP'] == 1
    assert summary.attempts == 2
    assert summary.failures == 1


def test_audit_alignment_reports_duplicates_and_unmatched_sessions(tmp_path):
    log = tmp_path / 'log.json'
    lines = [
        '[finished] g1 state=won level=1/1 score=0 actions=1',
        '[finished] g1 state=won level=1/1 score=0 actions=2',
        '[finished] g2 state=gave_up level=0/1 score=0 actions=3',
    ]
    log.write_text(json.dumps([{'stream_name': 'stdout', 'time': i, 'data': line + '\n'} for i, line in enumerate(lines)]), encoding='utf8')
    db_dir = tmp_path / 'dbs'; db_dir.mkdir()
    _db(db_dir, game='g1', pass_index=0)
    _db(db_dir, game='g3', pass_index=0)
    result = replay.audit_replays(log, db_dir)
    alignment = result['alignment']
    assert alignment['log_game_ids'] == ['g1', 'g2']
    assert alignment['sqlite_game_ids'] == ['g1', 'g3']
    assert alignment['unmatched_log_games'] == ['g2']
    assert alignment['unmatched_sqlite_games'] == ['g3']
    assert alignment['ambiguous_log_games'] == ['g1']
    assert result['game_alignment'] == [
        {'game_id': 'g1', 'log_record_count': 2, 'sqlite_session_count': 1, 'pass_ids': [0], 'status': 'matched_game_ambiguous_pass'},
        {'game_id': 'g2', 'log_record_count': 1, 'sqlite_session_count': 0, 'pass_ids': [], 'status': 'unmatched_log'},
        {'game_id': 'g3', 'log_record_count': 0, 'sqlite_session_count': 1, 'pass_ids': [0], 'status': 'unmatched_sqlite'},
    ]
    assert result['coverage']['session_count'] == 2
    assert result['coverage']['distinct_games'] == 2
    assert result['coverage']['transitions'] == 8
    assert 'counterfactual' in result['limitation'].lower()
