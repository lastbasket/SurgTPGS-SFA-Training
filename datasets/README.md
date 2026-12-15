# Datasets for CAT-Seg

This repository currently uses the following semantic segmentation datasets:

| Dataset | Processed directory | Classes | Class-name JSON | Registration |
| --- | --- | ---: | --- | --- |
| CaDiS v2 | `CaDisv2_coco_new/` | 36 | `cadis.json` | `cat_seg/data/datasets/register_cadis.py` |
| CholecSeg8k | `Cholecseg8k_coco_new/` | 13 | `cholecseg.json` | `cat_seg/data/datasets/register_cholecseg.py` |
| EndoVis 2018 | `endovis_coco_new/` | 12 | `endovis.json` | `cat_seg/data/datasets/register_endovis.py` |

The optional merged dataset `all_coco/` combines all three datasets and uses the 61 class names in `all.json`.

The `cholecseg8k.json` and `endovis_2018.json` files are equivalent copies of `cholecseg.json` and `endovis.json`, respectively.

## Local Path Setup

This repository does not include the raw or processed PNG datasets. Every path written as `/path/to/...` is a placeholder and must be replaced with a path on your own machine.

You can configure the dataset locations in any of these ways:

1. Place the raw datasets in `<repo>/datasets/Cholecseg8k`, `<repo>/datasets/endovis`, and `<repo>/datasets/CaDisv2`, then run the converter with its default paths.
2. Export `DETECTRON2_DATASETS=/path/to/your/datasets` before running the converter or any training script.
3. Pass `--raw-root /path/to/your/raw_datasets` and/or `--output-root /path/to/your/processed_datasets` to the converter explicitly.

If the processed dataset entries under `datasets/` are symlinks to another user's or another repository's storage, repoint them to your own data or replace them with real directories. Do not commit datasets to Git; the corresponding raw and processed directories are ignored by `.gitignore`.

## Dataset Location and Layout

Processed datasets are stored under the directory specified by `DETECTRON2_DATASETS`, which defaults to `./datasets` relative to the repository root.

```text
datasets/
├── CaDisv2_coco_new/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── annotations_detectron2/
│       ├── train/
│       └── val/
├── Cholecseg8k_coco_new/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── annotations_detectron2/
│       ├── train/
│       └── val/
├── endovis_coco_new/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── annotations_detectron2/
│       ├── train/
│       └── val/
└── all_coco/                 # Optional merged output
    ├── images/
    │   ├── train/
    │   └── val/
    └── annotations_detectron2/
        ├── train/
        └── val/
```

Images and semantic masks are PNG files. Converted masks are single-channel PNG files whose pixel values are contiguous class IDs.

## Dataset Details

### CaDiS v2

- **Raw directory:** `<raw-root>/CaDisv2/`
- **Raw layout:** `<video>/Images/*.png` and `<video>/Labels/*.png`
- **Classes:** 36 (`0–35`)
- **Class file:** `datasets/cadis.json`
- **Mask encoding:** Raw grayscale masks already contain class IDs `0–35` and are copied directly.
- **Training split:** All videos except `Video02`, `Video12`, and `Video22`.
- **Validation split:** `Video02`, `Video12`, and `Video22`.

### CholecSeg8k

- **Raw directory:** `<raw-root>/Cholecseg8k/`
- **Raw layout:** `<video>/<clip>/frame_<id>_endo.png` and `frame_<id>_endo_color_mask.png`
- **Classes:** 13 (`0–12`)
- **Class file:** `datasets/cholecseg.json` (also available as `datasets/cholecseg8k.json`)
- **Mask encoding:** RGB colour masks are mapped to contiguous class IDs `0–12`. Pixels outside the defined palette fall back to the background class.
- **Validation clips:**
  - `video01/video01_00080`
  - `video01/video01_00240`
  - `video01/video01_15019`
  - `video12/video12_15750`
  - `video17/video17_01803`
- **Training split:** All remaining clips.

### EndoVis 2018

- **Raw directory:** `<raw-root>/endovis/`
- **Raw layout:** `<release>/<sequence>/left_frames/frame*.png` and `<sequence>/labels/frame*.png`
- **Classes:** 12 (`0–11`)
- **Class file:** `datasets/endovis.json` (also available as `datasets/endovis_2018.json`)
- **Mask encoding:** RGB colour masks are mapped to contiguous class IDs `0–11`. Pixels outside the defined palette fall back to the background class.
- **Validation sequences:**
  - `endovis_2018_release_2/seq_5`
  - `endovis_2018_release_3/seq_9`
- **Training split:** All remaining valid sequences, excluding `seq_3`.

### Merged Dataset

When generated with `--combined`, `all_coco/` uses the class ordering in `datasets/all.json`:

| Dataset | Class IDs in `all_coco` |
| --- | --- |
| CaDiS v2 | `0–35` |
| EndoVis 2018 | `36–47` |
| CholecSeg8k | `48–60` |

## Converting Raw Data

Use the unified conversion script:

```text
datasets/prepare_surgical_to_coco.py
```

By default, it reads raw datasets from `<repo>/datasets` and writes converted datasets to the same directory. Set `DETECTRON2_DATASETS` to override that root, or pass `--raw-root` to read raw data from another location. Replace `/path/to/...` in every example with your own local path.

### Quick Start

From the repository root, print dataset split counts and validate input paths without writing files:

```bash
python datasets/prepare_surgical_to_coco.py --dry-run
```

If the raw datasets are outside `<repo>/datasets`:

```bash
python datasets/prepare_surgical_to_coco.py --raw-root /path/to/raw_datasets --dry-run
```

Example using a custom processed dataset directory:

```bash
export DETECTRON2_DATASETS=/path/to/your/datasets
python datasets/prepare_surgical_to_coco.py \
  --raw-root /path/to/your/raw_datasets \
  --combined
```

Convert all three datasets:

```bash
python datasets/prepare_surgical_to_coco.py
```

Convert all three datasets and also build `all_coco`:

```bash
python datasets/prepare_surgical_to_coco.py --combined
```

Convert a subset:

```bash
python datasets/prepare_surgical_to_coco.py --datasets cholecseg endovis
```

### Useful Options

| Option | Description |
| --- | --- |
| `--raw-root PATH` | Directory containing `CaDisv2/`, `Cholecseg8k/`, and `endovis/`. Default: `<repo>/datasets`, or the value of `DETECTRON2_DATASETS` when set. |
| `--output-root PATH` | Directory for converted datasets. Default: `<repo>/datasets`, or the value of `DETECTRON2_DATASETS` when set. |
| `--datasets NAME ...` | Select one or more of `cholecseg`, `endovis`, and `cadis`. |
| `--combined` | Also generate `all_coco` with the class-ID offsets described above. |
| `--overwrite` | Recreate outputs that already exist. Complete existing image/mask pairs are skipped otherwise. |
| `--replace-symlinks` | Replace existing output-directory symlinks with real directories. Without this flag, the script refuses to write through symlinks. |
| `--dry-run` | Validate raw files and print split counts without writing output. |

If `CAT-Seg/datasets` contains symlinks for the output directories, either replace them explicitly:

```bash
python datasets/prepare_surgical_to_coco.py --replace-symlinks --combined
```

or write to a different output root:

```bash
python datasets/prepare_surgical_to_coco.py --output-root /path/to/datasets --combined
```

See the main [README](../README.md#preparing-datasets-for-coco-style-training) for additional details.

## Dataset Registration

All three individual datasets use the same Detectron2 names:

```text
coco_2017_train_stuff_all_sem_seg
coco_2017_test_stuff_all_sem_seg
```

Only one registration should be enabled at a time in `cat_seg/data/datasets/__init__.py`. Currently, `register_endovis` is enabled; uncomment `register_cadis` or `register_cholecseg` when training or evaluating on those datasets.

The corresponding class names from the JSON files are used as CLIP text prompts, so the active JSON must match both the registered dataset and `MODEL.SEM_SEG_HEAD.NUM_CLASSES`.
