import sys
sys.path.insert(0, "/mnt/e/Kaggle/duck-gold/bundle/src/ARC3-Inference")

from inference.agent.tool_agent import ToolAgent
from inference.agent.runtime_state import Frame, HistoryEntry

agent = ToolAgent(model="m", api_key="k", base_url="http://127.0.0.1:9")
frame = Frame(grid=((0,),), step=5, level=1)
hist = [HistoryEntry(action="A", frame=Frame(grid=((0,),), step=1, level=1))]

priors = "Prior evidence from other games in this run:\n- UP had effect 'move player' in 6/6 uses across 1 game(s)"
prompt = agent._build_user_prompt(
    5,
    valid_actions=["ACTION1"],
    current_frame=frame,
    history_entries=hist,
    previous_step_summary=None,
    cgit_priors=priors,
)
assert priors in prompt, "priors missing from prompt"
prompt2 = agent._build_user_prompt(
    5, valid_actions=["ACTION1"], current_frame=frame, history_entries=hist,
    previous_step_summary=None, cgit_priors=None,
)
assert "Prior evidence" not in prompt2
print("CGIT prompt injection test PASSED")
