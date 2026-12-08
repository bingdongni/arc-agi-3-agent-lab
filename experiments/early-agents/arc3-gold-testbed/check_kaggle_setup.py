"""Render the Kaggle vLLM setup script with extra args and make sure it compiles."""
from inference.framework.kaggle import DuckKaggleVllmConfig, duck_kaggle_setup_command

script = duck_kaggle_setup_command(
    DuckKaggleVllmConfig(extra_args="--max-num-seqs 32 --gpu-memory-utilization 0.92")
)
i = script.find("VLLM_EXTRA_ARGS =")
print(script[i : i + 120])
body = script.split("\n", 1)[1].rsplit("PYSETUP", 1)[0]
compile(body, "setup", "exec")
print("setup script compiles")
