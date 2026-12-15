#!/usr/bin/env python3
"""Prepare CholecSeg8k, EndoVis 2018 and CaDiS v2 for CAT-Seg.

The script converts the raw datasets into the directory layout expected by
CAT-Seg/Detectron2:

    <output_root>/
      Cholecseg8k_coco_new/
      endovis_coco_new/
      CaDisv2_coco_new/
      all_coco/                       # only with --combined
        images/{train,val}/
        annotations_detectron2/{train,val}/

RGB colour masks from CholecSeg8k and EndoVis are converted to contiguous
class ids. CaDiS v2 already stores class ids in its grayscale masks and is
copied directly. Pixels with colours outside a dataset's palette fall back to
that dataset's background class, matching the original HyperCLIP scripts.
"""

from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
_configured_data_root = Path(
    os.environ.get("DETECTRON2_DATASETS", REPO_ROOT / "datasets")
).expanduser()
DEFAULT_DATA_ROOT = (
    _configured_data_root
    if _configured_data_root.is_absolute()
    else REPO_ROOT / _configured_data_root
)
DEFAULT_RAW_ROOT = DEFAULT_DATA_ROOT
DEFAULT_OUTPUT_ROOT = DEFAULT_DATA_ROOT

OUTPUT_DIR_NAMES = {
    "cholecseg": "Cholecseg8k_coco_new",
    "endovis": "endovis_coco_new",
    "cadis": "CaDisv2_coco_new",
    "combined": "all_coco",
}

# RGB colours and class order follow HyperCLIP's working-tree conversion
# scripts. The order is also the order of the corresponding class-name JSONs.
CHOLECSEG_CATEGORIES: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("Black Background", (127, 127, 127)),
    ("Abdominal Wall", (210, 140, 140)),
    ("Liver", (255, 114, 114)),
    ("Gastrointestinal Tract", (231, 70, 156)),
    ("Fat", (186, 183, 75)),
    ("Grasper", (170, 255, 0)),
    ("Connective Tissue", (255, 85, 0)),
    ("Blood", (255, 0, 0)),
    ("Cystic Duct", (255, 255, 0)),
    ("L-hook Electrocautery", (169, 255, 184)),
    ("Gallbladder", (255, 160, 165)),
    ("Hepatic Vein", (0, 50, 128)),
    ("Liver Ligament", (111, 74, 0)),
)

ENDOVIS_CATEGORIES: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("background-tissue", (0, 0, 0)),
    ("instrument-shaft", (0, 255, 0)),
    ("instrument-clasper", (0, 255, 255)),
    ("instrument-wrist", (125, 255, 12)),
    ("kidney-parenchyma", (255, 55, 0)),
    ("covered-kidney", (24, 55, 125)),
    ("thread", (187, 155, 25)),
    ("clamps", (0, 255, 125)),
    ("suturing-needle", (255, 255, 125)),
    ("suction-instrument", (123, 15, 175)),
    ("small-intestine", (124, 155, 5)),
    ("ultrasound-probe", (12, 255, 141)),
)

CHOLECSEG_VAL_EPISODES = {
    "video01/video01_00080",
    "video01/video01_00240",
    "video01/video01_15019",
    "video12/video12_15750",
    "video17/video17_01803",
}
ENDOVIS_VAL_SEQUENCES = {
    "endovis_2018_release_2/seq_5",
    "endovis_2018_release_3/seq_9",
}
ENDOVIS_SKIPPED_TRAIN_SEQUENCES = {"seq_3"}
CADIS_VAL_VIDEOS = {"Video02", "Video12", "Video22"}

# Offsets used by all_coco / datasets/all.json.
COMBINED_OFFSETS = {
    "cadis": 0,
    "endovis": 36,
    "cholecseg": 48,
}


@dataclass(frozen=True)
class SourcePair:
    dataset: str
    split: str
    image_path: Path
    label_path: Path
    individual_filename: str
    combined_filename: str


@dataclass(frozen=True)
class OutputWriter:
    root: Path
    overwrite: bool

    def directory(self, kind: str, split: str) -> Path:
        if kind == "images":
            return self.root / "images" / split
        if kind == "labels":
            return self.root / "annotations_detectron2" / split
        raise ValueError(f"Unknown output kind: {kind}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Unified conversion of CholecSeg8k, EndoVis 2018 and CaDiS v2 to "
            "CAT-Seg's COCO-style semantic-segmentation layout."
        )
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help=(
            "Directory containing Cholecseg8k/, endovis/ and CaDisv2/ "
            f"(default: {DEFAULT_RAW_ROOT})."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Output datasets directory (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("cholecseg", "endovis", "cadis"),
        default=["cholecseg", "endovis", "cadis"],
        help="Datasets to prepare (default: all three).",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Also write the merged all_coco dataset (CADIS + EndoVis + CholecSeg).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recreate outputs that already exist. Without this flag they are skipped.",
    )
    parser.add_argument(
        "--replace-symlinks",
        action="store_true",
        help=(
            "Replace an existing output-directory symlink with a real directory. "
            "By default the script refuses to write through symlinks."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate the raw data and print the split counts.",
    )
    return parser.parse_args()


def natural_key(path: Union[Path, str]) -> Tuple[object, ...]:
    """Sort paths so that frame2 comes before frame10."""
    parts = []
    for part in Path(path).parts:
        if part.isdigit():
            parts.append((0, int(part)))
        else:
            parts.append((1, part))
    return tuple(parts)


def require_dir(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{description} directory not found: {path}")


def add_pair(
    pairs: List[SourcePair],
    *,
    dataset: str,
    split: str,
    image_path: Path,
    label_path: Path,
    individual_filename: str,
    combined_filename: str,
) -> None:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not label_path.is_file():
        raise FileNotFoundError(f"Label not found: {label_path}")
    pairs.append(
        SourcePair(
            dataset=dataset,
            split=split,
            image_path=image_path,
            label_path=label_path,
            individual_filename=individual_filename,
            combined_filename=combined_filename,
        )
    )


def collect_cholecseg(raw_root: Path) -> List[SourcePair]:
    dataset_root = raw_root / "Cholecseg8k"
    require_dir(dataset_root, "CholecSeg8k")
    pairs: List[SourcePair] = []

    for video_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        for clip_dir in sorted(
            (p for p in video_dir.iterdir() if p.is_dir()), key=natural_key
        ):
            episode = f"{video_dir.name}/{clip_dir.name}"
            split = "val" if episode in CHOLECSEG_VAL_EPISODES else "train"
            image_paths = sorted(
                clip_dir.glob("*_endo.png"), key=lambda p: natural_key(p.name)
            )
            if not image_paths:
                raise RuntimeError(f"No CholecSeg8k frames found in {clip_dir}")

            for image_path in image_paths:
                label_name = image_path.name.replace("_endo.png", "_endo_color_mask.png")
                label_path = clip_dir / label_name
                add_pair(
                    pairs,
                    dataset="cholecseg",
                    split=split,
                    image_path=image_path,
                    label_path=label_path,
                    individual_filename=f"{video_dir.name}_{image_path.name}",
                    combined_filename=f"cholecseg_{video_dir.name}_{image_path.name}",
                )
    return pairs


def collect_endovis(raw_root: Path) -> List[SourcePair]:
    dataset_root = raw_root / "endovis"
    require_dir(dataset_root, "EndoVis")
    pairs: List[SourcePair] = []

    for release_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        for sequence_dir in sorted(
            (p for p in release_dir.iterdir() if p.is_dir()), key=natural_key
        ):
            sequence = f"{release_dir.name}/{sequence_dir.name}"
            split = "val" if sequence in ENDOVIS_VAL_SEQUENCES else "train"
            if (
                split == "train"
                and sequence_dir.name in ENDOVIS_SKIPPED_TRAIN_SEQUENCES
            ):
                continue

            frame_dir = sequence_dir / "left_frames"
            label_dir = sequence_dir / "labels"
            require_dir(frame_dir, f"{sequence} left_frames")
            require_dir(label_dir, f"{sequence} labels")
            image_paths = sorted(
                frame_dir.glob("frame*.png"), key=lambda p: natural_key(p.name)
            )
            if not image_paths:
                raise RuntimeError(f"No EndoVis frames found in {frame_dir}")

            for image_path in image_paths:
                add_pair(
                    pairs,
                    dataset="endovis",
                    split=split,
                    image_path=image_path,
                    label_path=label_dir / image_path.name,
                    individual_filename=(
                        f"{release_dir.name}_{sequence_dir.name}_{image_path.name}"
                    ),
                    combined_filename=(
                        f"endovis_{release_dir.name}_{sequence_dir.name}_{image_path.name}"
                    ),
                )
    return pairs


def collect_cadis(raw_root: Path) -> List[SourcePair]:
    dataset_root = raw_root / "CaDisv2"
    require_dir(dataset_root, "CaDiS v2")
    pairs: List[SourcePair] = []

    for video_dir in sorted(
        (p for p in dataset_root.iterdir() if p.is_dir()), key=natural_key
    ):
        split = "val" if video_dir.name in CADIS_VAL_VIDEOS else "train"
        image_dir = video_dir / "Images"
        label_dir = video_dir / "Labels"
        require_dir(image_dir, f"{video_dir.name} Images")
        require_dir(label_dir, f"{video_dir.name} Labels")
        image_paths = sorted(image_dir.glob("*.png"), key=natural_key)
        if not image_paths:
            raise RuntimeError(f"No CaDiS frames found in {image_dir}")

        for image_path in image_paths:
            add_pair(
                pairs,
                dataset="cadis",
                split=split,
                image_path=image_path,
                label_path=label_dir / image_path.name,
                individual_filename=image_path.name,
                combined_filename=f"cadis_{video_dir.name}_{image_path.name}",
            )
    return pairs


def collect_pairs(
    raw_root: Path, datasets: Sequence[str]
) -> Dict[str, List[SourcePair]]:
    collectors = {
        "cholecseg": collect_cholecseg,
        "endovis": collect_endovis,
        "cadis": collect_cadis,
    }
    return {name: collectors[name](raw_root) for name in datasets}


def print_counts(pairs_by_dataset: Dict[str, List[SourcePair]]) -> None:
    print("Raw data summary:")
    for dataset, pairs in pairs_by_dataset.items():
        train_count = sum(pair.split == "train" for pair in pairs)
        val_count = sum(pair.split == "val" for pair in pairs)
        print(
            f"  {dataset:<10} train={train_count:<5} val={val_count:<5} "
            f"total={len(pairs)}"
        )


def prepare_output_writer(
    output_root: Path,
    output_name: str,
    *,
    overwrite: bool = False,
    replace_symlinks: bool = False,
) -> OutputWriter:
    target = output_root / output_name

    if target.is_symlink():
        if not replace_symlinks:
            raise RuntimeError(
                f"Refusing to write through symlink: {target} -> "
                f"{target.resolve(strict=False)}. Remove it manually or pass "
                "--replace-symlinks."
            )
        target.unlink()

    if target.exists() and not target.is_dir():
        raise RuntimeError(f"Output path exists and is not a directory: {target}")

    for split in ("train", "val"):
        (target / "images" / split).mkdir(parents=True, exist_ok=True)
        (target / "annotations_detectron2" / split).mkdir(
            parents=True, exist_ok=True
        )

    return OutputWriter(root=target, overwrite=overwrite)


def build_color_lut(
    categories: Iterable[Tuple[str, Tuple[int, int, int]]], offset: int
) -> np.ndarray:
    """Build a 24-bit RGB lookup table; unmapped colours use class 0."""
    categories = tuple(categories)
    background_id = np.uint8(offset)
    lut = np.full(1 << 24, background_id, dtype=np.uint8)

    for train_id, (_, rgb) in enumerate(categories):
        r, g, b = rgb
        packed = (r << 16) | (g << 8) | b
        lut[packed] = np.uint8(offset + train_id)
    return lut


def read_packed_rgb(label_path: Path) -> np.ndarray:
    image = cv2.imread(str(label_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read label: {label_path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    packed = (rgb[..., 0].astype(np.uint32) << 16)
    packed |= rgb[..., 1].astype(np.uint32) << 8
    packed |= rgb[..., 2]
    return packed


def write_label(label: np.ndarray, output_path: Path) -> None:
    if not cv2.imwrite(str(output_path), label):
        raise RuntimeError(f"Failed to write label: {output_path}")


def run_conversion(
    pairs_by_dataset: Dict[str, List[SourcePair]],
    *,
    output_root: Path,
    selected_datasets: Sequence[str],
    combined: bool,
    overwrite: bool,
    replace_symlinks: bool,
) -> None:
    individual_writers: Dict[str, OutputWriter] = {}
    for dataset in selected_datasets:
        individual_writers[dataset] = prepare_output_writer(
            output_root,
            OUTPUT_DIR_NAMES[dataset],
            overwrite=overwrite,
            replace_symlinks=replace_symlinks,
        )

    combined_writer: Optional[OutputWriter] = None
    if combined:
        combined_writer = prepare_output_writer(
            output_root,
            OUTPUT_DIR_NAMES["combined"],
            overwrite=overwrite,
            replace_symlinks=replace_symlinks,
        )

    luts: Dict[Tuple[str, int], np.ndarray] = {}
    if "cholecseg" in pairs_by_dataset:
        luts[("cholecseg", 0)] = build_color_lut(CHOLECSEG_CATEGORIES, offset=0)
        if combined_writer is not None:
            offset = COMBINED_OFFSETS["cholecseg"]
            luts[("cholecseg", offset)] = build_color_lut(
                CHOLECSEG_CATEGORIES, offset=offset
            )
    if "endovis" in pairs_by_dataset:
        luts[("endovis", 0)] = build_color_lut(ENDOVIS_CATEGORIES, offset=0)
        if combined_writer is not None:
            offset = COMBINED_OFFSETS["endovis"]
            luts[("endovis", offset)] = build_color_lut(
                ENDOVIS_CATEGORIES, offset=offset
            )

    written = 0
    skipped = 0
    for dataset, pairs in pairs_by_dataset.items():
        for pair in tqdm(pairs, desc=f"{dataset:<10}", unit="image"):
            destinations: List[Tuple[OutputWriter, str]] = []

            writer = individual_writers.get(dataset)
            if writer is not None:
                destinations.append((writer, pair.individual_filename))

            if combined_writer is not None:
                destinations.append((combined_writer, pair.combined_filename))

            pending: List[Tuple[OutputWriter, Path, Path]] = []
            for writer, filename in destinations:
                dst_image = writer.directory("images", pair.split) / filename
                dst_label = writer.directory("labels", pair.split) / filename
                if (
                    not writer.overwrite
                    and dst_image.is_file()
                    and dst_label.is_file()
                ):
                    continue
                pending.append((writer, dst_image, dst_label))

            if not pending:
                skipped += 1
                continue

            for _, dst_image, _ in pending:
                shutil.copy2(pair.image_path, dst_image)

            if dataset in ("cholecseg", "endovis"):
                packed = read_packed_rgb(pair.label_path)

                for writer, _, dst_label in pending:
                    is_combined = (
                        combined_writer is not None
                        and writer.root == combined_writer.root
                    )
                    dataset_offset = COMBINED_OFFSETS[dataset] if is_combined else 0
                    lut = luts[(dataset, dataset_offset)]
                    write_label(lut[packed], dst_label)
            else:
                for _, _, dst_label in pending:
                    shutil.copy2(pair.label_path, dst_label)

            written += 1

    print(f"Conversion complete: processed={written}, skipped={skipped}")


def main() -> None:
    args = parse_args()
    raw_root = args.raw_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()

    print(f"Raw root:    {raw_root}")
    print(f"Output root: {output_root}")
    print(f"Datasets:    {', '.join(args.datasets)}")
    if args.combined:
        print("Merged output: all_coco")

    pairs_by_dataset = collect_pairs(raw_root, args.datasets)
    print_counts(pairs_by_dataset)

    if args.dry_run:
        print("Dry run only; no files were written.")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    run_conversion(
        pairs_by_dataset,
        output_root=output_root,
        selected_datasets=args.datasets,
        combined=args.combined,
        overwrite=args.overwrite,
        replace_symlinks=args.replace_symlinks,
    )


if __name__ == "__main__":
    main()
