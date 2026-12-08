import sys
sys.path.insert(0, "/mnt/e/Kaggle/duck-gold/bundle/src/ARC3-Inference")
sys.path.insert(0, "/mnt/e/Kaggle/duck-gold/bundle/src/tufa-arc-agi-framework/src")

from inference.agent.tool_agent import ToolAgent
a = ToolAgent(model="m", api_key="k", base_url="http://127.0.0.1:9")
items = [{"action": "ACTION1", "expect": [[0, 0, "M"]]}, {"action": "ACTION1"}]
out = a._normalize_python_actions(items)
print("tool_agent normalized:", out)
assert out[0].get("expect") == [[0, 0, "M"]], out
print("tool_agent layer OK")

from inference.framework import solver as S
exps = S._gold_extract_expectations({"actions": out})
print("expectations:", exps)
assert exps == [[[0, 0, "M"]], None]
print("extract layer OK")

# also sandbox-side normalization
from inference.agent.python_tool_sandbox import _SANDBOX_BOOTSTRAP
ns = {}
exec(_SANDBOX_BOOTSTRAP.split("def main()")[0], ns)
norm = ns["_normalize_actions"](items)
print("sandbox normalized:", norm)
assert norm[0].get("expect") == [[0, 0, "M"]], norm
print("sandbox layer OK")
