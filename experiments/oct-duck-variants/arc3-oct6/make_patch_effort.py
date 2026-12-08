"""Build patch 'effort-base': adds ARC3_REASONING_EFFORT_BASE to _harness_template_kwargs.

The patch is generated as a real `git diff` against the LF-normalised Franzen-patched baseline
(taaf/src, commit 'franzen-patched baseline (LF)'), so it applies cleanly with
`git apply --include=ARC3-Inference/*` from `{BUNDLE_DIR}/src` on Kaggle.
"""
import subprocess, sys, os

REPO = r"E:/Kaggle/arc3-oct6/taaf/src"
FILE = os.path.join(REPO, "ARC3-Inference", "inference", "agent", "tool_agent.py")
OUT = r"E:/Kaggle/arc3-oct6/patches/effort-base.patch"

OLD = '''        preserve_thinking = _preserve_thinking_kwarg()
        if preserve_thinking is not None:
            kwargs["preserve_thinking"] = preserve_thinking
        ladder = _reasoning_effort_ladder()
'''
NEW = '''        preserve_thinking = _preserve_thinking_kwarg()
        if preserve_thinking is not None:
            kwargs["preserve_thinking"] = preserve_thinking
        # Base reasoning effort for EVERY request (Qwen3.8 template: xhigh | medium | low).
        # The template only injects text for xhigh and low; medium adds none. A reduced rung
        # of the ladder below still overrides this base while it is active.
        base_effort = os.environ.get("ARC3_REASONING_EFFORT_BASE", "").strip()
        if base_effort:
            if base_effort not in ("xhigh", "medium", "low"):
                raise ValueError(f"ARC3_REASONING_EFFORT_BASE must be xhigh|medium|low, got {base_effort!r}")
            kwargs["reasoning_effort"] = base_effort
        ladder = _reasoning_effort_ladder()
'''

def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, encoding="utf-8")

assert git("status", "--short").stdout.strip() == "", "working tree must be clean before generating the patch"
src = open(FILE, "rb").read().decode("utf-8")
assert src.count(OLD) == 1, "anchor not found exactly once"
open(FILE, "wb").write(src.replace(OLD, NEW).encode("utf-8"))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
diff = git("diff", "--no-color").stdout
assert diff.startswith("diff --git a/ARC3-Inference/inference/agent/tool_agent.py"), diff[:200]
open(OUT, "wb").write(diff.encode("utf-8"))
print("patch written:", OUT, len(diff), "bytes;", diff.count("\n+"), "added lines")
# restore baseline so the tree stays clean for the next patch
git("checkout", "--", ".")
print("tree clean again:", git("status", "--short").stdout.strip() == "")
