import glob
import pickle
from pathlib import Path

import numpy as np


DATA_ROOT = Path("/home/ubuntu/interm/hzq/data/NOCS")

PRED_DIR = (
    DATA_ROOT
    / "segmentation_results"
    / "test_trainedwoMask"
)

GT_DIR = (
    DATA_ROOT
    / "segmentation_results"
    / "test_trainedwithMask"
)

OUTPUT_DIR = DATA_ROOT / "detection" / "REAL275"


def normalize_image_path(old_path):
    old_path = str(old_path).replace("\\", "/")
    marker = "/data/real/test/"

    if marker not in old_path:
        raise ValueError(f"无法解析 image_path: {old_path}")

    relative = old_path.split(marker, 1)[1]
    return "data/real/test/" + relative


def main():
    pred_files = sorted(
        glob.glob(str(PRED_DIR / "results_*.pkl"))
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    required_gt_fields = [
        "gt_class_ids",
        "gt_bboxes",
        "gt_RTs",
        "gt_scales",
        "gt_handle_visibility",
    ]

    print("prediction files:", len(pred_files))
    print("prediction source:", PRED_DIR)
    print("GT source:", GT_DIR)
    print("output:", OUTPUT_DIR)

    for index, pred_path_str in enumerate(pred_files, start=1):
        pred_path = Path(pred_path_str)
        gt_path = GT_DIR / pred_path.name

        if not gt_path.exists():
            raise FileNotFoundError(
                f"找不到对应 GT 文件: {gt_path}"
            )

        with open(pred_path, "rb") as f:
            pred_data = pickle.load(f)

        with open(gt_path, "rb") as f:
            gt_data = pickle.load(f)

        missing = [
            key
            for key in required_gt_fields
            if key not in gt_data
        ]
        if missing:
            raise KeyError(
                f"{gt_path} 缺少字段: {missing}"
            )

        gt_class_ids = np.asarray(
            gt_data["gt_class_ids"], dtype=np.int32
        )
        gt_bboxes = np.asarray(
            gt_data["gt_bboxes"], dtype=np.int32
        )
        gt_RTs = np.asarray(
            gt_data["gt_RTs"], dtype=np.float32
        )
        gt_scales = np.asarray(
            gt_data["gt_scales"], dtype=np.float32
        )
        gt_handle_visibility = np.asarray(
            gt_data["gt_handle_visibility"],
            dtype=np.int32,
        )

        gt_count = len(gt_class_ids)

        if not (
            len(gt_bboxes)
            == len(gt_RTs)
            == len(gt_scales)
            == len(gt_handle_visibility)
            == gt_count
        ):
            raise ValueError(
                f"{gt_path.name} GT 数量不一致: "
                f"class={len(gt_class_ids)}, "
                f"bbox={len(gt_bboxes)}, "
                f"RT={len(gt_RTs)}, "
                f"scale={len(gt_scales)}, "
                f"handle={len(gt_handle_visibility)}"
            )

        if "pred_mask" in pred_data:
            pred_masks = pred_data["pred_mask"]
        elif "pred_masks" in pred_data:
            pred_masks = pred_data["pred_masks"]
        else:
            raise KeyError(
                f"{pred_path} 缺少 pred_mask"
            )

        output = {
            "image_path": normalize_image_path(
                pred_data["image_path"]
            ),

            "gt_class_ids": gt_class_ids,
            "gt_bboxes": gt_bboxes,
            "gt_RTs": gt_RTs,
            "gt_scales": gt_scales,
            "gt_handle_visibility": gt_handle_visibility,

            "pred_class_ids": np.asarray(
                pred_data["pred_class_ids"]
            ),
            "pred_bboxes": np.asarray(
                pred_data["pred_bboxes"]
            ),
            "pred_scores": np.asarray(
                pred_data["pred_scores"]
            ),
            "pred_masks": np.asarray(pred_masks),
        }

        output_name = pred_path.name.replace(
            "results_test_",
            "results_real_test_",
        )
        output_path = OUTPUT_DIR / output_name

        with open(output_path, "wb") as f:
            pickle.dump(output, f)

        if index % 100 == 0 or index == len(pred_files):
            print(
                f"[{index}/{len(pred_files)}] "
                f"{output_path.name}"
            )

    print("done")


if __name__ == "__main__":
    main()