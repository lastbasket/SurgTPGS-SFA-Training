import os
import cv2
import shutil
import numpy as np
from tqdm import tqdm
from glob import glob
from pathlib import Path

ENDOVIS_CATEGORIES = [
    {"color": [0, 0, 0], "isthing": 1, "id": 1, "trainId": 36, "name": "background-tissue"},
    {"color": [0, 255, 0], "isthing": 1, "id": 2, "trainId": 37, "name": "instrument-shaft"},
    {"color": [0, 255, 255], "isthing": 1, "id": 3, "trainId": 38, "name": "instrument-clasper"},
    {"color": [125, 255, 12], "isthing": 1, "id": 4, "trainId": 39, "name": "instrument-wrist"},
    {"color": [255, 55, 0], "isthing": 1, "id": 5, "trainId": 40, "name": "kidney-parenchyma"},
    {"color": [24, 55, 125], "isthing": 1, "id": 6, "trainId": 41, "name": "covered-kidney"},
    {"color": [187, 155, 25], "isthing": 1, "id": 7, "trainId": 42, "name": "thread"},
    {"color": [0, 255, 125], "isthing": 1, "id": 8, "trainId": 43, "name": "clamps"},
    {"color": [255, 255, 125], "isthing": 1, "id": 9, "trainId": 44, "name": "suturing-needle"},
    {"color": [123, 15, 175], "isthing": 1, "id": 10, "trainId": 45, "name": "suction-instrument"},
    {"color": [124, 155, 5], "isthing": 1, "id": 11, "trainId": 46, "name": "intestine"},
    {"color": [12, 255, 141], "isthing": 1, "id": 12, "trainId": 47, "name": "ultrasound-probe"}, 
]

CHOLECSEG_CATEGORIES = [
    {"color": [127, 127, 127], "isthing": 1, "id": 1, "trainId": 48, "name": "Black Background"},
    {"color": [210, 140, 140], "isthing": 1, "id": 2, "trainId": 49, "name": "Abdominal Wall"},
    {"color": [255, 144, 144], "isthing": 1, "id": 3, "trainId": 50, "name": "Liver"},
    {"color": [231, 70, 156], "isthing": 1, "id": 4, "trainId": 51, "name": "Gastrointestinal Tract"},
    {"color": [186, 183, 75], "isthing": 1, "id": 5, "trainId": 52, "name": "Fat"},
    {"color": [170, 255, 0], "isthing": 1, "id": 6, "trainId": 53, "name": "Grasper"},
    {"color": [255, 85, 0], "isthing": 1, "id": 7, "trainId": 54, "name": "Connective Tissue"},
    {"color": [255, 0, 0], "isthing": 1, "id": 8, "trainId": 55, "name": "Blood"},
    {"color": [255, 255, 0], "isthing": 1, "id": 9, "trainId": 56, "name": "Cystic Duct"},
    {"color": [169, 255, 184], "isthing": 1, "id": 10, "trainId": 57, "name": "L-hook Electrocautery"},
    {"color": [255, 160, 165], "isthing": 1, "id": 11, "trainId": 58, "name": "Gallbladder"},
    {"color": [0, 50, 128], "isthing": 1, "id": 12, "trainId": 59, "name": "Hepatic Vein"},
    {"color": [111, 74, 0], "isthing": 1, "id": 13, "trainId": 60, "name": "Liver Ligament"},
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
cholecseg_dir = str(DATASETS_ROOT / "Cholecseg8k")
cadis_dir = str(DATASETS_ROOT / "CaDisv2")

output_dir = str(DATASETS_ROOT / "all_coco")

output_label_dir_train = os.path.join(output_dir, "annotations_detectron2", 'train')
output_label_dir_val = os.path.join(output_dir, "annotations_detectron2", 'val')
output_image_dir_train = os.path.join(output_dir, "images", 'train')
output_image_dir_val = os.path.join(output_dir, "images", 'val')
os.makedirs(output_label_dir_train, exist_ok=True)
os.makedirs(output_label_dir_val, exist_ok=True)
os.makedirs(output_image_dir_train, exist_ok=True)
os.makedirs(output_image_dir_val, exist_ok=True)

test_dir = ['video01/video01_00080', "video01/video01_00240", "video01/video01_15019", \
    "video12/video12_15750", "video17/video17_01803", 'endovis_2018_release_2/seq_5', "endovis_2018_release_3/seq_9", \
        'Video02', "Video12", "Video22"]

sub_dirs = os.listdir(cholecseg_dir)
for sub_dir in tqdm(sub_dirs, desc="Processing subdirectories"):
    sub_sub_dirs = os.listdir(os.path.join(cholecseg_dir, sub_dir))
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
                shutil.copy(ori_image_path, os.path.join(output_image_dir_val, f"cholecseg_{sub_dir}_"+os.path.basename(ori_image_path)))
                cv2.imwrite(os.path.join(output_label_dir_val, f"cholecseg_{sub_dir}_"+os.path.basename(ori_label_path)), new_label)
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
                shutil.copy(ori_image_path, os.path.join(output_image_dir_train, f"cholecseg_{sub_dir}_"+os.path.basename(ori_image_path)))
                cv2.imwrite(os.path.join(output_label_dir_train, f"cholecseg_{sub_dir}_"+os.path.basename(ori_label_path)), new_label)
                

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
                new_image_path = os.path.join(output_image_dir_val, f"endovis_{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_image_path))
                ori_label_path = os.path.join(endovis_dir, sub_dir, sub_sub_dir, "labels", f"frame{curr_idx:03d}.png")
                new_label_path = os.path.join(output_label_dir_val, f"endovis_{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_label_path))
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
                new_image_path = os.path.join(output_image_dir_train, f"endovis_{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_image_path))
                ori_label_path = os.path.join(endovis_dir, sub_dir, sub_sub_dir, "labels", f"frame{curr_idx:03d}.png")
                new_label_path = os.path.join(output_label_dir_train, f"endovis_{sub_dir}_{sub_sub_dir}_"+os.path.basename(ori_label_path))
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
                
sub_dirs = os.listdir(cholecseg_dir)
for sub_dir in tqdm(sub_dirs, desc="Processing subdirectories"):
    if not os.path.isdir(os.path.join(cholecseg_dir, sub_dir)):
        continue
    if f"{sub_dir}" in test_dir:
        ori_image_paths = glob(os.path.join(cadis_dir, sub_dir, "Images", "*.png"))
        for ori_image_path in tqdm(ori_image_paths, desc="Processing images"):
            ori_label_path = ori_image_path.replace("Images", "Labels")
            shutil.copy(ori_image_path, os.path.join(output_image_dir_val, f"cadis_{sub_dir}_"+os.path.basename(ori_image_path)))
            shutil.copy(ori_label_path, os.path.join(output_label_dir_val, f"cadis_{sub_dir}_"+os.path.basename(ori_label_path)))
    else:
        ori_image_paths = glob(os.path.join(cadis_dir, sub_dir, "Images", "*.png"))
        for ori_image_path in tqdm(ori_image_paths, desc="Processing images"):
            ori_label_path = ori_image_path.replace("Images", "Labels")
            shutil.copy(ori_label_path, os.path.join(output_label_dir_train, f"cadis_{sub_dir}_"+os.path.basename(ori_label_path)))
            shutil.copy(ori_image_path, os.path.join(output_image_dir_train, f"cadis_{sub_dir}_"+os.path.basename(ori_image_path)))
