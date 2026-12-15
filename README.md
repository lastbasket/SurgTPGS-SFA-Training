# SurgTPGS-SFA Training

This repository trains SurgTPGS with semantic feature aggregation (SFA). The main experiment uses a relevancy head plus the multi-scale `RelevancyAggregator`, and fine-tunes the attention layers of CLIP. Two additional scripts provide ablations without the aggregator and with CLIP frozen.

## Local Path Configuration

This repository does not bundle datasets, checkpoints, or model weights. All paths written as `/path/to/...` are placeholders and must be replaced with paths on your own machine.

| Item | How to configure | Default |
| --- | --- | --- |
| Processed datasets used for training | `export DETECTRON2_DATASETS=/path/to/your/datasets` | `<repo>/datasets` |
| Raw datasets used for conversion | `--raw-root /path/to/your/raw_datasets` or `DETECTRON2_DATASETS` | `<repo>/datasets` |
| Converted dataset output | `--output-root /path/to/your/datasets` or `DETECTRON2_DATASETS` | `<repo>/datasets` |
| YAML config | `CONFIG=/path/to/your/config.yaml` | Script-specific default under `configs/` |
| Training output | `OUTPUT_DIR=/path/to/your/outputs` | Script-specific default under the repository |
| Number of GPUs | `GPUS=4` | `4` |
| Initial model weights | `MODEL_WEIGHTS=/path/to/your/model_final.pth` or pass `MODEL.WEIGHTS /path/to/your/model_final.pth` | No initial weights unless set by the config |
| Checkpoint inspection | `CATSEG_CHECKPOINT=/path/to/your/model_final.pth` | `<repo>/outputs_cadis_relevancy/model_final.pth` |
| Checkpoint extraction | `CATSEG_EXTRACT_DIR=/path/to/your/run_dir` | `<repo>/outputs_endovis_agg_freeze_CLIP` |
| Conda environment | `CONDA_ENV=your_env ./run_relevancy_agg_freeze_CLIP.sh` | Use the currently active Python environment |

Example using custom dataset and output locations:

```bash
export DETECTRON2_DATASETS=/path/to/your/datasets
OUTPUT_DIR=/path/to/your/outputs \
MODEL_WEIGHTS=/path/to/your/model_final.pth \
GPUS=4 \
./run_relevancy_agg.sh
```

If `datasets/Cholecseg8k_coco_new`, `datasets/endovis_coco_new`, or `datasets/CaDisv2_coco_new` are symlinks to another location, either repoint them to your processed datasets or replace them with real directories. The dataset converter can replace them using `--replace-symlinks`.

## Datasets

Datasets are stored under `datasets/` (or under the directory specified by `DETECTRON2_DATASETS`). Both images and semantic masks are PNG files.

```text
datasets/
├── CaDisv2_coco_new/          # CaDiS v2, 36 classes, datasets/cadis.json
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── Cholecseg8k_coco_new/      # CholecSeg8k, 13 classes, datasets/cholecseg.json
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── endovis_coco_new/          # EndoVis 2018, 12 classes, datasets/endovis.json
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── all_coco/                  # Optional merged dataset, 61 classes, datasets/all.json
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── cadis.json
├── cholecseg.json
├── cholecseg8k.json
├── endovis.json
├── endovis_2018.json
└── all.json
```

CaDiS and EndoVis images and masks are matched by identical relative filenames, for example `Video15_frame004060.png`. Raw CholecSeg8k masks use `_endo_color_mask.png` while images use `_endo.png` (for example, `video01_frame_14859_endo.png` and `video01_frame_14859_endo_color_mask.png`). The unified converter described below outputs image and mask pairs with matching stems.

All three individual datasets use the same Detectron2 dataset names in code:

```text
coco_2017_train_stuff_all_sem_seg
coco_2017_test_stuff_all_sem_seg
```

Therefore, only one dataset registration should be enabled at a time. The active registration is controlled by `cat_seg/data/datasets/__init__.py` (currently `register_endovis` is uncommented; enable `register_cadis` or `register_cholecseg` for the other datasets). Class names come from the corresponding JSON file and are used as CLIP text prompts.

## Preparing Datasets for COCO-Style Training

The recommended conversion entry point is:

```text
datasets/prepare_surgical_to_coco.py
```

It converts CholecSeg8k, EndoVis 2018, and CaDiS v2 into the directory layout expected by this repository:

```text
<output-root>/
├── Cholecseg8k_coco_new/
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── endovis_coco_new/
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
├── CaDisv2_coco_new/
│   ├── images/{train,val}/
│   └── annotations_detectron2/{train,val}/
└── all_coco/                  # Only generated when --combined is specified
    ├── images/{train,val}/
    └── annotations_detectron2/{train,val}/
```

The script reads raw datasets from `<repo>/datasets` and writes converted datasets there by default. Set `DETECTRON2_DATASETS` to override that root, or pass `--raw-root` when the raw datasets are stored elsewhere. It requires Python with `opencv-python`, `numpy`, and `tqdm` installed.

### Quick Start

Run the following commands from the repository root. Validate the raw data and print split counts without writing files:

```bash
python datasets/prepare_surgical_to_coco.py --dry-run
```

If the raw datasets are outside `<repo>/datasets`, specify their directory explicitly:

```bash
python datasets/prepare_surgical_to_coco.py --raw-root /path/to/raw_datasets --dry-run
```

Generate the three individual datasets:

```bash
python datasets/prepare_surgical_to_coco.py
```

Generate the three individual datasets and the merged `all_coco` dataset:

```bash
python datasets/prepare_surgical_to_coco.py --combined
```

Convert only selected datasets:

```bash
python datasets/prepare_surgical_to_coco.py --datasets cholecseg cadis
```

If `CAT-Seg/datasets` already contains symlinks for the output directories, the script refuses to write through them by default. To replace those symlinks with real output directories under `CAT-Seg/datasets`:

```bash
python datasets/prepare_surgical_to_coco.py --replace-symlinks --combined
```

`--replace-symlinks` removes the existing output-directory symlinks. To keep them intact, write to another location instead:

```bash
python datasets/prepare_surgical_to_coco.py --output-root /path/to/output_datasets --combined
```

### Command-Line Options

| Option | Description |
| --- | --- |
| `--raw-root PATH` | Directory containing `Cholecseg8k/`, `endovis/`, and `CaDisv2/`. Default: `<repo>/datasets`, or the value of `DETECTRON2_DATASETS` when set. |
| `--output-root PATH` | Directory where converted datasets are written. Default: `<repo>/datasets`, or the value of `DETECTRON2_DATASETS` when set. |
| `--datasets cholecseg endovis cadis` | Select any subset of the three datasets. Default: all three. |
| `--combined` | Also generate `all_coco` with globally offset class IDs. |
| `--overwrite` | Recreate existing image/mask pairs. Without this flag, complete existing pairs are skipped. |
| `--replace-symlinks` | Replace existing output-directory symlinks with real directories. Without this flag, the script refuses to write through symlinks. |
| `--dry-run` | Validate input files and print split counts without writing output. |

### Splits and Label Mapping

The conversion follows the splits used by the original HyperCLIP scripts:

- **CholecSeg8k**: Uses the designated validation clips (`video01/video01_00080`, `video01/video01_00240`, `video01/video01_15019`, `video12/video12_15750`, and `video17/video17_01803`); the remaining clips are used for training. RGB colour masks are mapped to contiguous class IDs `0–12`.
- **EndoVis 2018**: Uses `endovis_2018_release_2/seq_5` and `endovis_2018_release_3/seq_9` for validation, and excludes `seq_3` from training. RGB colour masks are mapped to contiguous class IDs `0–11`.
- **CaDiS v2**: Uses `Video02`, `Video12`, and `Video22` for validation; the remaining videos are used for training. Grayscale class-ID masks (`0–35`) are copied directly.

With `--combined`, class IDs are remapped to match `datasets/all.json`:

| Dataset | Combined class IDs |
| --- | --- |
| CaDiS v2 | `0–35` |
| EndoVis 2018 | `36–47` |
| CholecSeg8k | `48–60` |

The standalone conversion scripts at the repository root (`cholecseg2coco.py`, `endovis2coco.py`, `cadis2coco.py`, and `all2coco.py`) are retained as copies from HyperCLIP for reference. Prefer `datasets/prepare_surgical_to_coco.py` for new conversions; it also avoids the legacy CaDiS directory-traversal and CholecSeg liver-colour mapping issues.

## Training

Run the following commands from an activated Python environment. `run_relevancy_agg_freeze_CLIP.sh` can also activate a conda environment when `CONDA_ENV` is set and conda is available.

All launchers support `CONFIG`, `GPUS`, and `OUTPUT_DIR`. The aggregator launchers also support `MODEL_WEIGHTS`. Replace these values with paths and settings for your own machine.

### Main Experiment

```bash
./run_relevancy_agg.sh
```

This uses `configs/vitb_384_relevancy_aggregator.yaml`, which combines the relevancy head with `USE_MULTI_SCALE_AGGREGATION` and sets `CLIP_FINETUNE=attention`. By default, the launcher uses 4 GPUs and writes to `outputs_cholecseg_agg_new`. The class configuration still follows `configs/vitb_384.yaml` and therefore uses the 36 CaDiS classes from `datasets/cadis.json`; change `NUM_CLASSES` and the class JSON options when training on another dataset.

### Ablation: Relevancy Head Without Aggregator

```bash
sh run_relevancy.sh
```

This uses `configs/vitb_384_relevancy.yaml` with `USE_RELEVANCY_HEAD=True` and no multi-scale aggregator. By default, it uses 4 GPUs, passes `--resume`, and writes to `outputs_cadis_relevancy`.

### Ablation: Aggregator With Frozen CLIP

```bash
./run_relevancy_agg_freeze_CLIP.sh
```

This starts from the main experiment configuration and overrides it with `CLIP_FINETUNE=frozen`, `NUM_CLASSES=12`, and the EndoVis class files (`datasets/endovis.json`). By default, it uses 4 GPUs (`CUDA_VISIBLE_DEVICES=0,1,2,3`) and writes to `outputs_endovis_agg_freeze_CLIP`.

## Citation

```bibtex
@article{huang2026surgtpgs++,
        title={SurgTPGS++: Text-promptable Gaussian Splatting with dense features aggregation for semantic 4D surgical scene understanding},
        author={Huang, Yiming and Bai, Long and Cui, Beilei and Yuan, Kun and Wang, Guankun and Hoque, Mobarak I and Padoy, Nicolas and Navab, Nassir and Ren, Hongliang},
        journal={Medical Image Analysis},
        pages={104318},
        year={2026},
        publisher={Elsevier}
      }
```
