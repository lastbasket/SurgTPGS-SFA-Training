import os
import cv2
import shutil
import numpy as np
from tqdm import tqdm
from glob import glob
from pathlib import Path


CHOLECSEG_CATEGORIES = [
    {"color": [127, 127, 127], "isthing": 1, "id": 1, "trainId": 0, "name": "Black Background"},
    {"color": [210, 140, 140], "isthing": 1, "id": 2, "trainId": 1, "name": "Abdominal Wall"},
    {"color": [255, 114, 114], "isthing": 1, "id": 3, "trainId": 2, "name": "Liver"},
    {"color": [231, 70, 156], "isthing": 1, "id": 4, "trainId": 3, "name": "Gastrointestinal Tract"},
    {"color": [186, 183, 75], "isthing": 1, "id": 5, "trainId": 4, "name": "Fat"},
    {"color": [170, 255, 0], "isthing": 1, "id": 6, "trainId": 5, "name": "Grasper"},
    {"color": [255, 85, 0], "isthing": 1, "id": 7, "trainId": 6, "name": "Connective Tissue"},
    {"color": [255, 0, 0], "isthing": 1, "id": 8, "trainId": 7, "name": "Blood"},
    {"color": [255, 255, 0], "isthing": 1, "id": 9, "trainId": 8, "name": "Cystic Duct"},
    {"color": [169, 255, 184], "isthing": 1, "id": 10, "trainId": 9, "name": "L-hook Electrocautery"},
    {"color": [255, 160, 165], "isthing": 1, "id": 11, "trainId": 10, "name": "Gallbladder"},
    {"color": [0, 50, 128], "isthing": 1, "id": 12, "trainId": 11, "name": "Hepatic Vein"},
    {"color": [111, 74, 0], "isthing": 1, "id": 13, "trainId": 12, "name": "Liver Ligament"},
]

REPO_ROOT = Path(__file__).resolve().parent
_configured_data_root = Path(
    os.environ.get("DETECTRON2_DATASETS", REPO_ROOT / "datasets")
).expanduser()
DATASETS_ROOT = (
    _configured_data_root
    if _configured_data_root.is_absolute()
    else REPO_ROOT / _configured_data_root
)

cholecseg_dir = str(DATASETS_ROOT / "Cholecseg8k")
output_dir = str(DATASETS_ROOT / "Cholecseg8k_coco_new")

output_label_dir_train = os.path.join(output_dir, "annotations_detectron2", 'train')
output_label_dir_val = os.path.join(output_dir, "annotations_detectron2", 'val')
output_image_dir_train = os.path.join(output_dir, "images", 'train')
output_image_dir_val = os.path.join(output_dir, "images", 'val')
os.makedirs(output_label_dir_train, exist_ok=True)
os.makedirs(output_label_dir_val, exist_ok=True)
os.makedirs(output_image_dir_train, exist_ok=True)
os.makedirs(output_image_dir_val, exist_ok=True)

test_dir = ['video01/video01_00080', "video01/video01_00240", "video01/video01_15019", \
    "video12/video12_15750", "video17/video17_01803"]

sub_dirs = sorted(os.listdir(cholecseg_dir))
for sub_dir in tqdm(sub_dirs, desc="Processing subdirectories"):
    sub_sub_dirs = sorted(os.listdir(os.path.join(cholecseg_dir, sub_dir)))
    for sub_sub_dir in tqdm(sub_sub_dirs, desc="Processing subsubdirectories"):
        if f"{sub_dir}/{sub_sub_dir}" in test_dir:
            image_idx = int(sub_sub_dir.split("_")[-1])
            image_len = len(os.listdir(os.path.join(cholecseg_dir, sub_dir, sub_sub_dir)))//4
            for i in tqdm(range(image_len), desc="Processing images"):
                curr_idx = image_idx + i
                ori_image_path = os.path.join(cholecseg_dir, sub_dir, sub_sub_dir, f"frame_{curr_idx}_endo.png")
                ori_label_path = os.path.join(cholecseg_dir, sub_dir, sub_sub_dir, f"frame_{curr_idx}_endo_color_mask.png")
                label = cv2.imread(ori_label_path)
                label = cv2.cvtColor(label, cv2.COLOR_BGR2RGB)
                new_label = np.zeros((label.shape[0], label.shape[1]), dtype=np.uint8)
                for category in CHOLECSEG_CATEGORIES:
                    match = np.all(label == category["color"], axis=-1)
                    new_label[match] = category["trainId"]
                    # print(category["name"], np.unique(match), category["trainId"])
                    
                shutil.copy(ori_image_path, os.path.join(output_image_dir_val, f"{sub_dir}_"+os.path.basename(ori_image_path)))
                cv2.imwrite(os.path.join(output_label_dir_val, f"{sub_dir}_"+os.path.basename(ori_label_path)), new_label)
        else:
            image_idx = int(sub_sub_dir.split("_")[-1])
            image_len = len(os.listdir(os.path.join(cholecseg_dir, sub_dir, sub_sub_dir)))//4
            for i in tqdm(range(image_len), desc="Processing images"):
                curr_idx = image_idx + i
                ori_image_path = os.path.join(cholecseg_dir, sub_dir, sub_sub_dir, f"frame_{curr_idx}_endo.png")
                ori_label_path = os.path.join(cholecseg_dir, sub_dir, sub_sub_dir, f"frame_{curr_idx}_endo_color_mask.png")
                label = cv2.imread(ori_label_path)
                label = cv2.cvtColor(label, cv2.COLOR_BGR2RGB)
                new_label = np.zeros((label.shape[0], label.shape[1]), dtype=np.uint8)
                for category in CHOLECSEG_CATEGORIES:
                    match = np.all(label == category["color"], axis=-1)
                    new_label[match] = category["trainId"]
                    # print(category["name"], np.unique(match), category["trainId"])
                    
                shutil.copy(ori_image_path, os.path.join(output_image_dir_train, f"{sub_dir}_"+os.path.basename(ori_image_path)))
                cv2.imwrite(os.path.join(output_label_dir_train, f"{sub_dir}_"+os.path.basename(ori_label_path)), new_label)
