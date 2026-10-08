import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg

COCO_CATEGORIES = [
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
    {"color": [124, 155, 5], "isthing": 1, "id": 11, "trainId": 10, "name": "intestine"},
    {"color": [12, 255, 141], "isthing": 1, "id": 12, "trainId": 11, "name": "ultrasound-probe"},
]


def _get_coco_stuff_meta():
    stuff_ids = [k["id"] for k in COCO_CATEGORIES]
    assert len(stuff_ids) == 12, len(stuff_ids)

    stuff_dataset_id_to_contiguous_id = {k: i for i, k in enumerate(stuff_ids)}
    stuff_classes = [k["name"] for k in COCO_CATEGORIES]

    ret = {
        "stuff_dataset_id_to_contiguous_id": stuff_dataset_id_to_contiguous_id,
        "stuff_classes": stuff_classes,
    }
    return ret

def register_all_coco_stuff_10k(root):
    root = os.path.join(root, "endovis_coco_new")
    meta = _get_coco_stuff_meta()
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
