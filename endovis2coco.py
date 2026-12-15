import os
import cv2
import shutil
import numpy as np
from tqdm import tqdm
from glob import glob
from pathlib import Path

ENDOVIS_CATEGORIES = [
    {"color": [0, 0, 0], "isthing": 1, "id": 1, "trainId": 0, "name": "background-tissue"},
    {"color": [0, 255, 0], "isthing": 1, "id": 2, "trainId": 1, "name": "instrument-shaft"},
    {"color": [0, 255, 255], "isthing": 1, "id": 3, "trainId": 2, "name": "instrument-clasper"},
    {"color": [125, 255, 12], "isthing": 1, "id": 4, "trainId": 3, "name": "instrument-wrist"},
    {"color": [255, 55, 0], "isthing": 1, "id": 5, "trainId": 4, "name": "kidney-parenchyma"},
    {"color": [24, 55, 125], "isthing": 1, "id": 6, "trainId": 5, "name": "covered-kidney"},
    {"color": [187, 155, 25], "isthing": 1, "id": 7, "trainId": 6, "name": "thread"},
    {"color": [0, 255, 125], "isthing": 1, "id": 8, "trainId": 7, "name": "clamps"},
    {"color": [255, 255, 125], "isthing": 1, "id": 9, "trainId": 8, "name": "suturing-needle"},
    {"color": [123, 15, 175], "isthing": 1, "id": 10, "trainId": 9, "name": "suction-instrument"},
    {"color": [124, 155, 5], "isthing": 1, "id": 11, "trainId": 10, "name": "small-intestine"},
    {"color": [12, 255, 141], "isthing": 1, "id": 12, "trainId": 11, "name": "ultrasound-probe"},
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

endovis_dir = str(DATASETS_ROOT / "endovis")
output_dir = str(DATASETS_ROOT / "endovis_coco_new")

output_label_dir_train = os.path.join(output_dir, "annotations_detectron2", 'train')
output_label_dir_val = os.path.join(output_dir, "annotations_detectron2", 'val')
output_image_dir_train = os.path.join(output_dir, "images", 'train')
output_image_dir_val = os.path.join(output_dir, "images", 'val')
os.makedirs(output_label_dir_train, exist_ok=True)
os.makedirs(output_label_dir_val, exist_ok=True)
os.makedirs(output_image_dir_train, exist_ok=True)
os.makedirs(output_image_dir_val, exist_ok=True)

test_dir = ['endovis_2018_release_2/seq_5', "endovis_2018_release_3/seq_9"]

sub_dirs = os.listdir(endovis_dir)
for sub_dir in tqdm(sub_dirs, desc="Processing subdirectories"):
    if not os.path.isdir(os.path.join(endovis_dir, sub_dir)):
        continue
    sub_sub_dirs = os.listdir(os.path.join(endovis_dir, sub_dir))
    for sub_sub_dir in tqdm(sub_sub_dirs, desc="Processing subsubdirectories"):
        if not os.path.isdir(os.path.join(endovis_dir, sub_dir, sub_sub_dir)):
            continue
        if f"{sub_dir}/{sub_sub_dir}" in test_dir:
            image_len = len(os.listdir(os.path.join(endovis_dir, sub_dir, sub_sub_dir, "left_frames")))
            for i in tqdm(range(image_len), desc="Processing images"):
                curr_idx = i
                ori_image_path = os.path.join(endovis_dir, sub_dir, sub_sub_dir, "left_frames", f"frame{curr_idx:03d}.png")
                new_image_path = os.path.join(output_image_dir_val, f"{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_image_path))
                ori_label_path = os.path.join(endovis_dir, sub_dir, sub_sub_dir, "labels", f"frame{curr_idx:03d}.png")
                new_label_path = os.path.join(output_label_dir_val, f"{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_label_path))
                if os.path.exists(new_image_path) and os.path.exists(new_label_path):
                    continue
                label = cv2.imread(ori_label_path)
                label = cv2.cvtColor(label, cv2.COLOR_BGR2RGB)
                new_label = np.zeros((label.shape[0], label.shape[1]), dtype=np.uint8)
                for category in ENDOVIS_CATEGORIES:
                    match = np.all(label == category["color"], axis=-1)
                    new_label[match] = category["trainId"]
                shutil.copy(ori_image_path, new_image_path)
                cv2.imwrite(new_label_path, new_label)
        else:
            if sub_sub_dir == "seq_3":
                continue
            image_len = len(os.listdir(os.path.join(endovis_dir, sub_dir, sub_sub_dir, "left_frames")))
            for i in tqdm(range(image_len), desc="Processing images"):
                curr_idx = i
                ori_image_path = os.path.join(endovis_dir, sub_dir, sub_sub_dir, "left_frames", f"frame{curr_idx:03d}.png")
                new_image_path = os.path.join(output_image_dir_train, f"{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_image_path))
                ori_label_path = os.path.join(endovis_dir, sub_dir, sub_sub_dir, "labels", f"frame{curr_idx:03d}.png")
                new_label_path = os.path.join(output_label_dir_train, f"{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_label_path))
                if os.path.exists(new_image_path) and os.path.exists(new_label_path):
                    continue
                label = cv2.imread(ori_label_path)
                label = cv2.cvtColor(label, cv2.COLOR_BGR2RGB)
                new_label = np.zeros((label.shape[0], label.shape[1]), dtype=np.uint8)
                for category in ENDOVIS_CATEGORIES:
                    match = np.all(label == category["color"], axis=-1)
                    new_label[match] = category["trainId"]
                shutil.copy(ori_image_path, new_image_path)
                cv2.imwrite(new_label_path, new_label)
