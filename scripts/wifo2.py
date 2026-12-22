"""Run upstream Tiny Dense with FP32 evaluation to avoid BComplex32."""
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
src, weights, data = map(Path, sys.argv[1:])
sys.path.insert(0, str(src))
from inference import InferenceRunner
InferenceRunner._autocast_context = lambda self: nullcontext()
sys.argv = ["main.py", "--device_id", "0", "--task", "recovery", "--size", "tinypro",
            "--MoE", "False", "--mask_strategy_random", "none", "--mask_strategy", "temporal",
            "--mask_ratio", "0.25", "--dataset", "D17", "--data_root", str(data),
            "--file_load_path", str(weights), "--few_ratio", "0.0", "--t_patch_size", "4",
            "--patch_size", "4", "--batch_size", "16", "--pos_emb", "SinCos_3D"]
runpy.run_path(str(src / "main.py"), run_name="__main__")
