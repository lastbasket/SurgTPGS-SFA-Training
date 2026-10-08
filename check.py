import torch


ckpt_path = "/mnt/data2_hdd/yiming/CAT-Seg/outputs_cadis_relevancy/model_final.pth"
ckpt = torch.load(ckpt_path, map_location="cpu")
print(ckpt['model'].keys())