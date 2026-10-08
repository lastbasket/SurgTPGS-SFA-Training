import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg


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

def _get_coco_stuff_meta():
    stuff_ids = [k["id"] for k in CADIS_CATEGORIES]
    assert len(stuff_ids) == 36, len(stuff_ids)

    stuff_dataset_id_to_contiguous_id = {k: i for i, k in enumerate(stuff_ids)}
    stuff_classes = [k["name"] for k in CADIS_CATEGORIES]

    ret = {
        "stuff_dataset_id_to_contiguous_id": stuff_dataset_id_to_contiguous_id,
        "stuff_classes": stuff_classes,
    }
    return ret

def register_all_coco_stuff_10k(root):
    root = os.path.join(root, "CaDisv2_coco_new")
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
