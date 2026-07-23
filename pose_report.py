import argparse
import csv
import glob
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


DATA_ROOT = Path("/home/ubuntu/interm/hzq/data/NOCS")
CLASS_NAMES = {1: "bottle", 2: "bowl", 3: "camera", 4: "can", 5: "laptop", 6: "mug"}
SYMMETRIC_CLASSES = {1, 2, 4}
K = np.array([[591.0125, 0.0, 322.525], [0.0, 590.16775, 244.11084], [0.0, 0.0, 1.0]])
BOX_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 3),
    (4, 5), (4, 6), (5, 7), (6, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def bbox_iou(a, b):
    y1, x1 = max(a[0], b[0]), max(a[1], b[1])
    y2, x2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y2 - y1) * max(0, x2 - x1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def rotation(rt):
    u, _, vt = np.linalg.svd(rt[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def rotation_error(pred, gt, class_id):
    rp, rg = rotation(pred), rotation(gt)
    if class_id in SYMMETRIC_CLASSES:
        # Bottle, bowl and can are rotationally symmetric around their Y axis.
        cosine = np.clip(np.dot(rp[:, 1], rg[:, 1]), -1.0, 1.0)
    else:
        relative = rp @ rg.T
        cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def translation_error(pred, gt):
    return float(np.linalg.norm(pred[:3, 3] - gt[:3, 3]) * 100.0)


def absolute_size(rt, scale):
    # RT stores a uniform object scale in its 3x3 block; scale stores XYZ proportions.
    uniform_scale = float(np.mean(np.linalg.svd(rt[:3, :3], compute_uv=False)))
    return np.asarray(scale, dtype=np.float64).reshape(3) * uniform_scale


def size_errors(pred_rt, pred_scale, gt_rt, gt_scale):
    pred_size = absolute_size(pred_rt, pred_scale)
    gt_size = absolute_size(gt_rt, gt_scale)
    absolute_cm = float(np.mean(np.abs(pred_size - gt_size)) * 100.0)
    relative = float(np.linalg.norm(pred_size - gt_size) / max(np.linalg.norm(gt_size), 1e-8) * 100.0)
    return absolute_cm, relative


def status(iou, rot_deg, trans_cm):
    if iou < 0.25:
        return "detection_issue"
    if rot_deg < 10.0 and trans_cm < 2.0:
        return "good"
    if rot_deg >= 15.0 or trans_cm >= 5.0:
        return "pose_issue"
    return "borderline"


def project(point):
    if point[2] <= 1e-6:
        return None
    pixel = K @ point
    return tuple(np.round(pixel[:2] / pixel[2]).astype(int))


def box_corners(scale):
    x, y, z = np.asarray(scale, dtype=np.float64).reshape(3) / 2.0
    return np.array([
        [x, y, z], [x, -y, z], [-x, y, z], [-x, -y, z],
        [x, y, -z], [x, -y, -z], [-x, y, -z], [-x, -y, -z],
    ])


def draw_3d_box(image, rt, scale, color, thickness):
    corners = box_corners(scale)
    points = (np.asarray(rt[:3, :3]) @ corners.T).T + np.asarray(rt[:3, 3]).reshape(1, 3)
    pixels = [project(point) for point in points]
    for start, end in BOX_EDGES:
        if pixels[start] is not None and pixels[end] is not None:
            cv2.line(image, pixels[start], pixels[end], color, thickness, cv2.LINE_AA)


def draw_axes(image, rt, label, colors, thickness):
    r, t = rotation(rt), rt[:3, 3]
    origin = project(t)
    if origin is None:
        return

    axis_length = 0.08
    cv2.putText(image, label, (origin[0] + 5, origin[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[0], 1, cv2.LINE_AA)
    for axis, color in zip(range(3), colors):
        endpoint = project(t + axis_length * r[:, axis])
        if endpoint is not None:
            cv2.line(image, origin, endpoint, color, thickness, cv2.LINE_AA)
    cv2.circle(image, origin, 3, colors[0], -1, cv2.LINE_AA)


def image_path_from_result(result_file):
    stem = Path(result_file).stem.replace("results_real_test_", "")
    scene, frame = stem.rsplit("_", 1)
    return DATA_ROOT / "real" / "test" / scene / f"{frame}_color.png"


def save_visual(row, data, result_file, output_dir):
    image = cv2.imread(str(image_path_from_result(result_file)))
    if image is None:
        return

    gt_rt = data["gt_RTs"][row["gt_index"]]
    pred_rt = data["pred_RTs"][row["pred_index"]]
    gt_scale = data["gt_scales"][row["gt_index"]]
    pred_scale = data["pred_scales"][row["pred_index"]]
    gt_size = absolute_size(gt_rt, gt_scale)
    pred_size = absolute_size(pred_rt, pred_scale)

    # Boxes show translation, rotation and size together. GT is green; prediction is red.
    draw_3d_box(image, gt_rt, gt_scale, (40, 220, 40), 2)
    draw_3d_box(image, pred_rt, pred_scale, (40, 40, 255), 2)
    draw_axes(image, gt_rt, "GT", [(0, 0, 150), (0, 150, 0), (150, 0, 0)], 2)
    draw_axes(image, pred_rt, "Pred", [(0, 0, 255), (0, 255, 0), (255, 0, 0)], 4)

    pose_text = (
        f'{row["class_name"]} | {row["status"]} | '
        f'rot {row["rot_deg"]:.2f} deg | trans {row["trans_cm"]:.2f} cm | '
        f'bbox IoU {row["bbox_iou"]:.2f}'
    )
    gt_size_text = f'GT size {gt_size.round(3).tolist()} m (green box)'
    pred_size_text = (
        f'Pred size {pred_size.round(3).tolist()} m (red box) | '
        f'size error {row["size_rel_pct"]:.1f}%'
    )
    cv2.rectangle(image, (0, 0), (image.shape[1], 68), (20, 20, 20), -1)
    cv2.putText(image, pose_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, gt_size_text, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 220, 40), 1, cv2.LINE_AA)
    cv2.putText(image, pred_size_text, (8, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 40, 255), 1, cv2.LINE_AA)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / Path(result_file).with_suffix(".png").name), image)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--tag", required=True, help="For example: epoch_60")
    parser.add_argument("--per_class", type=int, default=2)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    report_dir = result_dir / f"pose_report_{args.tag}"
    report_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(result_dir / "results_*.pkl")))
    if not files:
        raise FileNotFoundError(f"No results_*.pkl files found in {result_dir}")
    rows, cache = [], {}
    unmatched_gt = 0

    for result_file in files:
        with open(result_file, "rb") as handle:
            data = pickle.load(handle)
        missing = {"gt_scales", "pred_scales"} - set(data)
        if missing:
            raise KeyError(f"{result_file} is missing size fields: {sorted(missing)}")
        cache[result_file] = data
        candidates = []
        for gi, class_id in enumerate(data["gt_class_ids"]):
            for pi, pred_class in enumerate(data["pred_class_ids"]):
                if class_id == pred_class:
                    candidates.append((bbox_iou(data["gt_bboxes"][gi], data["pred_bboxes"][pi]), gi, pi))

        used_gt, used_pred = set(), set()
        for iou, gi, pi in sorted(candidates, reverse=True):
            if gi in used_gt or pi in used_pred:
                continue
            used_gt.add(gi)
            used_pred.add(pi)
            class_id = int(data["gt_class_ids"][gi])
            rot_deg = rotation_error(data["pred_RTs"][pi], data["gt_RTs"][gi], class_id)
            trans_cm = translation_error(data["pred_RTs"][pi], data["gt_RTs"][gi])
            size_mae_cm, size_rel_pct = size_errors(
                data["pred_RTs"][pi],
                data["pred_scales"][pi],
                data["gt_RTs"][gi],
                data["gt_scales"][gi],
            )
            rows.append({
                "file": Path(result_file).name,
                "result_file": result_file,
                "gt_index": gi,
                "pred_index": pi,
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "score": float(data["pred_scores"][pi]),
                "bbox_iou": float(iou),
                "rot_deg": rot_deg,
                "trans_cm": trans_cm,
                "size_mae_cm": size_mae_cm,
                "size_rel_pct": size_rel_pct,
                "status": status(iou, rot_deg, trans_cm),
            })
        unmatched_gt += len(data["gt_class_ids"]) - len(used_gt)

    csv_path = report_dir / "instance_metrics.csv"
    if not rows:
        raise RuntimeError("No GT/prediction instances could be matched by class")
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_path = report_dir / "summary.txt"
    with open(summary_path, "w") as handle:
        handle.write(f"result files: {len(files)}\nmatched instances: {len(rows)}\nunmatched GT: {unmatched_gt}\n\n")
        for class_id, class_name in CLASS_NAMES.items():
            group = [row for row in rows if row["class_id"] == class_id]
            if not group:
                continue
            rot = np.array([row["rot_deg"] for row in group])
            trans = np.array([row["trans_cm"] for row in group])
            size_mae = np.array([row["size_mae_cm"] for row in group])
            size_rel = np.array([row["size_rel_pct"] for row in group])
            counts = Counter(row["status"] for row in group)
            handle.write(
                f"{class_name}: n={len(group)}, rot_median={np.median(rot):.2f} deg, "
                f"trans_median={np.median(trans):.2f} cm, "
                f"size_mae_median={np.median(size_mae):.2f} cm, "
                f"size_rel_median={np.median(size_rel):.2f}%, "
                f"good={counts['good']}, borderline={counts['borderline']}, "
                f"pose_issue={counts['pose_issue']}, detection_issue={counts['detection_issue']}\n"
            )

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["class_name"], row["status"])].append(row)
    for (class_name, label), group in grouped.items():
        if label == "good":
            selected = sorted(group, key=lambda row: (row["rot_deg"] + row["trans_cm"], -row["bbox_iou"]))[:args.per_class]
        else:
            selected = sorted(group, key=lambda row: (row["rot_deg"] + row["trans_cm"], -row["bbox_iou"]), reverse=True)[:args.per_class]
        for row in selected:
            save_visual(row, cache[row["result_file"]], row["result_file"], report_dir / "visuals" / label / class_name)

    for class_id, class_name in CLASS_NAMES.items():
        group = [row for row in rows if row["class_id"] == class_id]
        selected = sorted(group, key=lambda row: row["size_rel_pct"], reverse=True)[:args.per_class]
        for row in selected:
            save_visual(
                row,
                cache[row["result_file"]],
                row["result_file"],
                report_dir / "visuals" / "size_issue" / class_name,
            )

    print(f"report: {report_dir}")
    print(f"instance CSV: {csv_path}")
    print(f"summary: {summary_path}")
    print(f"visuals: {report_dir / 'visuals'}")


if __name__ == "__main__":
    main()
