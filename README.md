# SurgTPGS-SFA Training

训练 SurgTPGS 的 semantic feature aggregation（SFA）。主实验用 relevancy head 加多尺度 RelevancyAggregator，并微调 CLIP 的 attention。另外两个脚本是去掉 aggregator、以及冻结 CLIP 的 ablation。

## 数据集

数据放在 `datasets/` 下（或 `DETECTRON2_DATASETS` 指向的目录）。图片和标注都是 PNG。

```
datasets/
├── CaDisv2_coco_new/          # CaDis v2, 36 classes, datasets/cadis.json
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── Cholecseg8k_coco_new/      # CholecSeg8k, 13 classes, datasets/cholecseg.json
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── endovis_coco_new/          # EndoVis 2018, 12 classes, datasets/endovis.json
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── cadis.json
├── cholecseg.json
└── endovis.json
```

CaDis 和 EndoVis 的图片与 mask 同名，例如 `Video15_frame004060.png`。CholecSeg8k 的 mask 比图片多 `_color_mask`：`video01_frame_14859_endo.png` 对应 `video01_frame_14859_endo_color_mask.png`。

三个数据集在代码里共用同一个 Detectron2 名字（`coco_2017_train_stuff_all_sem_seg` / `coco_2017_test_stuff_all_sem_seg`）。实际加载哪一个，由 `cat_seg/data/datasets/__init__.py` 里打开的 `register_cadis`、`register_cholecseg` 或 `register_endovis` 决定。类别名来自对应的 json，并作为 CLIP 的文本 prompt。

## 训练

主实验：

```bash
./run_relevancy_agg.sh
```

`configs/vitb_384_relevancy_aggregator.yaml`：relevancy head + `USE_MULTI_SCALE_AGGREGATION`，`CLIP_FINETUNE=attention`。默认 4 卡，输出目录 `outputs_cholecseg_agg_new`。类别沿用 `configs/vitb_384.yaml` 里的 CaDis（36 类，`datasets/cadis.json`）。

Ablation，只有 relevancy head，没有 aggregator：

```bash
sh run_relevancy.sh
```

`configs/vitb_384_relevancy.yaml`，`USE_RELEVANCY_HEAD=True`。默认 4 卡，`--resume`，输出目录 `outputs_cadis_relevancy`。

Ablation，保留 aggregator，但冻结 CLIP：

```bash
./run_relevancy_agg_freeze_CLIP.sh
```

在主实验配置上改成 `CLIP_FINETUNE=frozen`，并用 EndoVis（12 类，`datasets/endovis.json`）。默认 4 卡（`CUDA_VISIBLE_DEVICES=0,1,2,3`），输出目录 `outputs_endovis_agg_freeze_CLIP`。
