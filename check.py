import os
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parent
ckpt_path = Path(
    os.environ.get(
        "CATSEG_CHECKPOINT",
        REPO_ROOT / "outputs_cadis_relevancy" / "model_final.pth",
    )
).expanduser()
ckpt = torch.load(ckpt_path, map_location="cpu")
print(ckpt['model'].keys())
