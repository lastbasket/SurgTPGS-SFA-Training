import os
import cv2
import shutil
import numpy as np
from tqdm import tqdm
from glob import glob
from pathlib import Path

CADIS_CATEGORIES = [
    {"color": [0, 0, 0], "isthing": 1, "id": 1, "trainId": 0, "name": "Pupil"},
    {"color": [1, 1, 1], "isthing": 1, "id": 2, "trainId": 1, "name": "Surgical Tape"},
    {"color": [2, 2, 2], "isthing": 1, "id": 3, "trainId": 2, "name": "Hand"},
    {"color": [3, 3, 3], "isthing": 1, "id": 4, "trainId": 3, "name": "Eye Retractors"},
    {"color": [4, 4, 4], "isthing": 1, "id": 5, "trainId": 4, "name": "Iris"},
    {"color": [5, 5, 5], "isthing": 1, "id": 6, "trainId": 5, "name": "Skin"},
    {"color": [6, 6, 6], "isthing": 1, "id": 7, "trainId": 6, "name": "Cornea"},
    {"color": [7, 7, 7], "isthing": 1, "id": 8, "trainId": 7, "name": "Hydro. Cannula"},
    {"color": [8, 8, 8], "isthing": 1, "id": 9, "trainId": 8, "name": "Visc. Cannula"},
    {"color": [9, 9, 9], "isthing": 1, "id": 10, "trainId": 9, "name": "Cap. Cystotome"},
    {"color": [10, 10, 10], "isthing": 1, "id": 11, "trainId": 10, "name": "Rycroft Cannula"},
    {"color": [11, 11, 11], "isthing": 1, "id": 12, "trainId": 11, "name": "Bonn Forceps"},
    {"color": [12, 12, 12], "isthing": 1, "id": 13, "trainId": 12, "name": "Primary Knife"},
    {"color": [13, 13, 13], "isthing": 1, "id": 14, "trainId": 13, "name": "Ph. Handpiece"},
    {"color": [14, 14, 14], "isthing": 1, "id": 15, "trainId": 14, "name": "Lens Injector"},
    {"color": [15, 15, 15], "isthing": 1, "id": 16, "trainId": 15, "name": "I/A Handpiece"},
    {"color": [16, 16, 16], "isthing": 1, "id": 17, "trainId": 16, "name": "Secondary Knife"},
    {"color": [17, 17, 17], "isthing": 1, "id": 18, "trainId": 17, "name": "Micromanipulator"},
    {"color": [18, 18, 18], "isthing": 1, "id": 19, "trainId": 18, "name": "I/A Handpiece Handle"},
    {"color": [19, 19, 19], "isthing": 1, "id": 20, "trainId": 19, "name": "Cap. Forceps"},
    {"color": [20, 20, 20], "isthing": 1, "id": 21, "trainId": 20, "name": "R. Cannula Handle"},
    {"color": [21, 21, 21], "isthing": 1, "id": 22, "trainId": 21, "name": "Ph. Handpiece Handle"},
    {"color": [22, 22, 22], "isthing": 1, "id": 23, "trainId": 22, "name": "Cap. Cystotome Handle"},
    {"color": [23, 23, 23], "isthing": 1, "id": 24, "trainId": 23, "name": "Sec. Knife Handle"},
    {"color": [24, 24, 24], "isthing": 1, "id": 25, "trainId": 24, "name": "Lens Injector Handle"},
    {"color": [25, 25, 25], "isthing": 1, "id": 26, "trainId": 25, "name": "Suture Needle"},
    {"color": [26, 26, 26], "isthing": 1, "id": 27, "trainId": 26, "name": "Needle Holder"},
    {"color": [27, 27, 27], "isthing": 1, "id": 28, "trainId": 27, "name": "Charleux Cannula"},
    {"color": [28, 28, 28], "isthing": 1, "id": 29, "trainId": 28, "name": "Primary Knife Handle"},
    {"color": [29, 29, 29], "isthing": 1, "id": 30, "trainId": 29, "name": "Vitrectomy Handpiece"},
    {"color": [30, 30, 30], "isthing": 1, "id": 31, "trainId": 30, "name": "Mendez Ring"},
    {"color": [31, 31, 31], "isthing": 1, "id": 32, "trainId": 31, "name": "Marker"},
    {"color": [32, 32, 32], "isthing": 1, "id": 33, "trainId": 32, "name": "Hydrosdissection Cannula Handle"},
    {"color": [33, 33, 33], "isthing": 1, "id": 34, "trainId": 33, "name": "Troutman Forceps"},
    {"color": [34, 34, 34], "isthing": 1, "id": 35, "trainId": 34, "name": "Cotton"},
    {"color": [35, 35, 35], "isthing": 1, "id": 36, "trainId": 35, "name": "Iris Hooks"},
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

cadis_dir = str(DATASETS_ROOT / "CaDisv2")
output_dir = str(DATASETS_ROOT / "CaDisv2_coco_new")

output_label_dir_train = os.path.join(output_dir, "annotations_detectron2", 'train')
output_label_dir_val = os.path.join(output_dir, "annotations_detectron2", 'val')
output_image_dir_train = os.path.join(output_dir, "images", 'train')
output_image_dir_val = os.path.join(output_dir, "images", 'val')
os.makedirs(output_label_dir_train, exist_ok=True)
os.makedirs(output_label_dir_val, exist_ok=True)
os.makedirs(output_image_dir_train, exist_ok=True)
os.makedirs(output_image_dir_val, exist_ok=True)

test_dir = ['Video02', "Video12", "Video22"]

sub_dirs = os.listdir(cadis_dir)
for sub_dir in tqdm(sub_dirs, desc="Processing subdirectories"):
    if not os.path.isdir(os.path.join(cadis_dir, sub_dir)):
        continue
    if f"{sub_dir}" in test_dir:
        ori_image_paths = glob(os.path.join(cadis_dir, sub_dir, "Images", "*.png"))
        for ori_image_path in tqdm(ori_image_paths, desc="Processing images"):
            ori_label_path = ori_image_path.replace("Images", "Labels")
            shutil.copy(ori_image_path, os.path.join(output_image_dir_val, os.path.basename(ori_image_path)))
            shutil.copy(ori_label_path, os.path.join(output_label_dir_val, os.path.basename(ori_label_path)))
    else:
        ori_image_paths = glob(os.path.join(cadis_dir, sub_dir, "Images", "*.png"))
        for ori_image_path in tqdm(ori_image_paths, desc="Processing images"):
            ori_label_path = ori_image_path.replace("Images", "Labels")
            shutil.copy(ori_label_path, os.path.join(output_label_dir_train, os.path.basename(ori_label_path)))
            shutil.copy(ori_image_path, os.path.join(output_image_dir_train, os.path.basename(ori_image_path)))
