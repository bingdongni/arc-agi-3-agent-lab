"""The opt-in workspace traverses the original solver, sandbox and live REST."""
import hashlib
import io
import json
import pathlib
import pickle


def test_original_pickle_scoring_reuses_data_and_functions_in_isolated_game_sessions(tmp_path,monkeypatch):
    import test_scoring_path as transport
    from inference.agent.tool_agent import ToolAgent,_ChatCompletionResult

    class PortableUnpickler(pickle.Unpickler):
        def find_class(self,module,name):
            if module=='pathlib' and name=='PosixPath' and pathlib.os.name=='nt':
                return pathlib.WindowsPath
            return super().find_class(module,name)

    root=pathlib.Path(__file__).resolve().parents[1]
    payload=(root/'frozen/benchmark_initial.pkl').read_bytes()
    assert hashlib.sha256(payload).hexdigest()=='7f619ac0831bfc4d138365681fc46de2f7107b54e2d62bbb3194b65d9aec1d67'
    bm=PortableUnpickler(io.BytesIO(payload)).load()
    bm.solver.concurrency=120;bm.solver.analyzer_timeout=30
    monkeypatch.delenv('ARC3_ANALYZER_HEALTH_URL',raising=False)
    monkeypatch.setenv('ARC3_PERSISTENT_DATA','1')
    monkeypatch.setenv('ARC3_PERSISTENT_FUNCTIONS','1')
    monkeypatch.setenv('ARC3_MAX_ACTIVE_STREAMS','2')
    monkeypatch.setenv('ARC3_SANDBOX_TEMP_DIR',str(tmp_path))
    calls=[]

    def completion(self,messages,**kwargs):
        session=str(self._session_runtime_dir)
        first=not getattr(self,'_workspace_fixture_called',False)
        self._workspace_fixture_called=True
        code=(f'cache={{"session":{session!r},"path":["UP"]}}\ndef next_move(): return cache["path"][0]'
              if first else f'assert cache["session"]=={session!r}\naction([next_move()])')
        calls.append((session,first))
        return _ChatCompletionResult(message={'role':'assistant','content':'','tool_calls':[
            {'id':'workspace_fixture','type':'function','function':{'name':'python','arguments':json.dumps({'code':code})}}]},
            finish_reason='tool_calls',usage={'completion_tokens':1,'prompt_tokens':1})

    monkeypatch.setattr(ToolAgent,'_chat_completion',completion)
    bm.solver.analyzer_factory=lambda game,index:ToolAgent(model='fixture',provider='vllm',base_url='http://127.0.0.1:1/v1',timeout=1)
    actual,_=transport.exercise_generated_scoring(tmp_path,monkeypatch,bm.solver)
    assert len(actual.game_runs)==2 and all(run.state=='won' for run in actual.game_runs)
    assert len(set(session for session,_ in calls))==2
    assert sum(first for _,first in calls)==2 and len(calls)==4
