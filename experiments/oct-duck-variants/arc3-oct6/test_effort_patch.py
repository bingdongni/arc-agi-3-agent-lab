"""CPU contract test for patches/effort-base.patch (no GPU, no model).

Applies the patch to a throw-away clone of the Franzen-patched baseline, imports the real
tool_agent module (stubbing heavy third-party imports if they are missing locally) and checks
what `_harness_template_kwargs` returns for every combination that matters.
"""
import importlib, os, shutil, subprocess, sys, types, tempfile

REPO = r"E:/Kaggle/arc3-oct6/taaf/src"
PATCH = r"E:/Kaggle/arc3-oct6/patches/effort-base.patch"
tmp = tempfile.mkdtemp(prefix="effort_test_", dir=r"E:/Kaggle/arc3-oct6")
try:
    subprocess.run(["git", "clone", "-q", REPO, tmp], check=True)
    r = subprocess.run(["git", "-C", tmp, "apply", "--include=ARC3-Inference/*", PATCH], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    sys.path.insert(0, os.path.join(tmp, "ARC3-Inference"))

    # stub any third-party module that is not installed locally
    def stub(name):
        if name in sys.modules: return
        try:
            importlib.import_module(name)
        except Exception:
            m = types.ModuleType(name); m.__getattr__ = lambda n: type(n, (), {}); sys.modules[name] = m
    for n in ("requests", "requests.exceptions", "PIL", "PIL.Image", "numpy", "taaf", "taaf.game", "arc_agi", "matplotlib"):
        stub(n)
    try:
        ta = importlib.import_module("inference.agent.tool_agent")
    except Exception as e:  # report what blocks the import, then fall back to source-level checks
        print("IMPORT FAILED:", type(e).__name__, e); raise

    class Dummy: pass
    d = Dummy(); d._reasoning_effort_rung = -1
    f = ta.ToolAgent._harness_template_kwargs

    def kw(env, rung=-1):
        for k in ("ARC3_REASONING_EFFORT_BASE", "ARC3_REASONING_EFFORT_LADDER"): os.environ.pop(k, None)
        os.environ.update(env); d._reasoning_effort_rung = rung
        return f(d)

    assert "reasoning_effort" not in kw({}), "default must be unchanged (xhigh via template default)"
    assert kw({"ARC3_REASONING_EFFORT_BASE": "medium"})["reasoning_effort"] == "medium"
    assert kw({"ARC3_REASONING_EFFORT_BASE": "low"})["reasoning_effort"] == "low"
    # ladder rung must override the base while active
    got = kw({"ARC3_REASONING_EFFORT_BASE": "medium", "ARC3_REASONING_EFFORT_LADDER": "low"}, rung=0)
    assert got["reasoning_effort"] == "low", got
    # ladder inactive (rung -1) -> base applies
    got = kw({"ARC3_REASONING_EFFORT_BASE": "medium", "ARC3_REASONING_EFFORT_LADDER": "low"}, rung=-1)
    assert got["reasoning_effort"] == "medium", got
    # xhigh base + default ladder behaviour (ladder only, base unset)
    got = kw({"ARC3_REASONING_EFFORT_LADDER": "medium,low"}, rung=1)
    assert got["reasoning_effort"] == "low", got
    got = kw({"ARC3_REASONING_EFFORT_LADDER": "medium,low"}, rung=-1)
    assert "reasoning_effort" not in got, got
    # invalid value must fail loudly, not be silently ignored by the server
    try:
        kw({"ARC3_REASONING_EFFORT_BASE": "high"}); raise SystemExit("invalid base accepted!")
    except ValueError:
        pass
    print("effort-base contract tests: ALL PASS")
    print("sample kwargs (base=medium, ladder rung 0 'low'):", kw({"ARC3_REASONING_EFFORT_BASE": "medium", "ARC3_REASONING_EFFORT_LADDER": "low"}, rung=0))
finally:
    sys.path = [p for p in sys.path if tmp not in p]
    shutil.rmtree(tmp, ignore_errors=True)
