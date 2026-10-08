import torch

output_dir = "outputs_endovis_agg_freeze_CLIP"
data = torch.load(f"{output_dir}/model_final.pth")

new_path = f"{output_dir}/model_endovis_freeze_CLIP_extract.pth"
agg_path = f"{output_dir}/model_endovis_freeze_CLIP_agg.pth"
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