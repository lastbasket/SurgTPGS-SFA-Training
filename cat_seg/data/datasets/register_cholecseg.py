import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg

CHOLECSEG_CATEGORIES = [
    {"color": [80, 80, 80], "isthing": 1, "id": 0, "trainId": 0, "name": "Black Background"},
    {"color": [17, 17, 17], "isthing": 1, "id": 1, "trainId": 1, "name": "Abdominal Wall"},
    {"color": [33, 33, 33], "isthing": 1, "id": 2, "trainId": 2, "name": "Liver"},
    {"color": [19, 19, 19], "isthing": 1, "id": 3, "trainId": 3, "name": "Gastrointestinal Tract"},
    {"color": [18, 18, 18], "isthing": 1, "id": 4, "trainId": 4, "name": "Fat"},
    {"color": [49, 49, 49], "isthing": 1, "id": 5, "trainId": 5, "name": "Grasper"},
    {"color": [35, 35, 35], "isthing": 1, "id": 6, "trainId": 6, "name": "Connective Tissue"},
    {"color": [36, 36, 36], "isthing": 1, "id": 7, "trainId": 7, "name": "Blood"},
    {"color": [37, 37, 37], "isthing": 1, "id": 8, "trainId": 8, "name": "Cystic Duct"},
    {"color": [50, 50, 50], "isthing": 1, "id": 9, "trainId": 9, "name": "L-hook Electrocautery"},
    {"color": [34, 34, 34], "isthing": 1, "id": 10, "trainId": 10, "name": "Gallbladder"},
    {"color": [51, 51, 51], "isthing": 1, "id": 11, "trainId": 11, "name": "Hepatic Vein"},
    {"color": [5, 5, 5], "isthing": 1, "id": 12, "trainId": 12, "name": "Liver Ligament"},
]


def _get_cholecseg_meta():
    stuff_ids = [k["id"] for k in CHOLECSEG_CATEGORIES]
    assert len(stuff_ids) == 13, len(stuff_ids)

    stuff_dataset_id_to_contiguous_id = {k: i for i, k in enumerate(stuff_ids)}
    stuff_classes = [k["name"] for k in CHOLECSEG_CATEGORIES]

    ret = {
        "stuff_dataset_id_to_contiguous_id": stuff_dataset_id_to_contiguous_id,
        "stuff_classes": stuff_classes,
    }
    return ret

def register_all_coco_stuff_10k(root):
    root = os.path.join(root, "Cholecseg8k_coco_new")
    meta = _get_cholecseg_meta()
    for name, image_dirname, sem_seg_dirname in [
        ("train", "images/train", "annotations_detectron2/train"),
        ("test", "images/val", "annotations_detectron2/val"),
    ]:
        image_dir = os.path.join(root, image_dirname)
        gt_dir = os.path.join(root, sem_seg_dirname)
        name = f"coco_2017_{name}_stuff_all_sem_seg"
        DatasetCatalog.register(
            name, lambda x=image_dir, y=gt_dir: load_sem_seg(y, x, gt_ext="png", image_ext="png")
        )
        MetadataCatalog.get(name).set(
            image_root=image_dir,
            sem_seg_root=gt_dir,
            evaluator_type="sem_seg",
            ignore_label=255,
            **meta,
        )

_root = os.getenv("DETECTRON2_DATASETS", "datasets")
register_all_coco_stuff_10k(_root)
