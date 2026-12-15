import os
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parent
output_dir = Path(
    os.environ.get(
        "CATSEG_EXTRACT_DIR",
        REPO_ROOT / "outputs_endovis_agg_freeze_CLIP",
    )
).expanduser()
data = torch.load(output_dir / "model_final.pth")

new_path = output_dir / "model_endovis_freeze_CLIP_extract.pth"
agg_path = output_dir / "model_endovis_freeze_CLIP_agg.pth"
new_data = {}
for key, val in data['model'].items():
    if "clip" in key:
        new_data[key.replace("sem_seg_head.predictor.clip_model.", "")] = val
        
torch.save(new_data, new_path)

agg_data = {}
for key, val in data['model'].items():
    if "relevancy_aggregator" in key:
        agg_data[key.replace("sem_seg_head.predictor.relevancy_aggregator.", "")] = val
torch.save(agg_data, agg_path)
