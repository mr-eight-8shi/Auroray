import csv
import os
import time
import cv2
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from ..core import BoundaryBuilder, V1Filter


class NYUDepthEvaluator:
    """Standard NYU-DEPTH edge evaluator computing ODS, OIS, Precision/Recall, and AP."""

    SUPPORTED_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
    DEFAULT_SPLITS = ("val", "train")
    ALL_METHODS = ("v1", "canny", "sobel", "laplacian")
    METHOD_LABELS = {
        "v1": "Auroray  ",
        "canny": "Canny    ",
        "sobel": "Sobel    ",
        "laplacian": "Laplacian",
    }

    def __init__(
        self,
        config,
        nyu_depth_root=None,
        img_root=None,
        depth_root=None,
        splits=("val",),
        target_width=500,
        tolerance=2,
        num_thresholds=50,
        depth_scale=1000.0,
        depth_jump_ratio=0.05,
        sobel_ksize=3,
        laplacian_ksize=3,
    ):
        self.config = config
        self.device = getattr(
            config, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.space_dir = getattr(config, "space_dir", "space")
        self.dataset_dir = getattr(config, "dataset_dir", "dataset")

        self.nyu_depth_root = (
            nyu_depth_root
            or getattr(config, "nyu_depth_dir", None)
            or getattr(config, "nyu_depth_root", None)
            or os.path.join(self.dataset_dir, "NYU-DEPTH")
        )
        self.img_root = img_root or getattr(config, "nyu_depth_img_dir", None)
        self.depth_root = depth_root or getattr(config, "nyu_depth_depth_dir", None)

        self.splits = self._normalize_splits(splits)
        self.target_width = (
            None if target_width is None or int(target_width) <= 0 else int(target_width)
        )
        self.tolerances = self._normalize_tolerances(tolerance)
        self.tolerance = self.tolerances[0]
        self.num_thresholds = max(9, int(num_thresholds))
        self.thresholds = np.linspace(0.02, 0.98, self.num_thresholds, dtype=np.float32)

        self.depth_scale = float(depth_scale) if depth_scale and float(depth_scale) > 0 else 1000.0
        self.depth_jump_ratio = max(1e-4, float(depth_jump_ratio))

        self.sobel_ksize = (
            int(sobel_ksize) if int(sobel_ksize) % 2 == 1 else int(sobel_ksize) + 1
        )
        self.laplacian_ksize = (
            int(laplacian_ksize)
            if int(laplacian_ksize) % 2 == 1
            else int(laplacian_ksize) + 1
        )

        self.boundary_builder = BoundaryBuilder()
        self._kernel_cache = {}

        print(
            f"[NYUDepthEvaluator] device={self.device} | root={self.nyu_depth_root} | "
            f"width={self.target_width or 'original'} | tols={self.tolerances}px | "
            f"n_thresh={self.num_thresholds}"
        )

    @staticmethod
    def _normalize_tolerances(tolerance):
        if tolerance is None:
            return [2]
        if isinstance(tolerance, str):
            items = [p.strip() for p in tolerance.split(",") if p.strip()]
        elif isinstance(tolerance, (list, tuple, set)):
            items = list(tolerance)
        else:
            items = [tolerance]
        vals = sorted({max(0, int(v)) for v in items})
        return vals or [2]

    def _normalize_splits(self, splits):
        if splits is None:
            return ["val"]
        raw = splits.split(",") if isinstance(splits, str) else list(splits)
        cleaned = [str(s).strip().lower() for s in raw if str(s).strip()]
        if not cleaned or "all" in cleaned:
            return list(self.DEFAULT_SPLITS)
        return cleaned

    def _normalize_methods(self, methods):
        if methods is None:
            return ["v1", "canny"]
        raw = methods.split(",") if isinstance(methods, str) else list(methods)
        valid = []
        for m in raw:
            key = str(m).strip().lower()
            if key in ("v1", "v1filter", "auroray"):
                key = "v1"
            elif key in ("lap", "laplacian"):
                key = "laplacian"
            if key in self.ALL_METHODS and key not in valid:
                valid.append(key)
        return valid or ["v1", "canny"]

    def _load_v1_model(self):
        t0 = time.time()
        model = V1Filter(self.config).load_pretrained()
        model.eval()
        print(f"V1Filter loaded in {time.time() - t0:.2f}s")
        return model

    def _get_ellipse_kernel(self, tolerance):
        tol = int(tolerance)
        kernel = self._kernel_cache.get(tol)
        if kernel is None:
            ksize = 2 * tol + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
            self._kernel_cache[tol] = kernel
        return kernel

    def _resize_width(self, pil_img):
        if self.target_width is None:
            return pil_img
        w, h = pil_img.size
        if w > self.target_width:
            new_h = max(1, int(round(h * (self.target_width / w))))
            return pil_img.resize((self.target_width, new_h), Image.Resampling.BILINEAR)
        return pil_img

    def _resolve_split_dirs(self, split_name):
        img_candidates = []
        if self.img_root:
            img_candidates.extend([
                os.path.join(self.img_root, split_name),
                self.img_root,
            ])
        if self.nyu_depth_root:
            img_candidates.extend([
                os.path.join(self.nyu_depth_root, "images", split_name),
                os.path.join(self.nyu_depth_root, "rgb", split_name),
                os.path.join(self.nyu_depth_root, split_name, "images"),
            ])

        depth_candidates = []
        if self.depth_root:
            depth_candidates.extend([
                os.path.join(self.depth_root, split_name),
                self.depth_root,
            ])
        if self.nyu_depth_root:
            depth_candidates.extend([
                os.path.join(self.nyu_depth_root, "depth", split_name),
                os.path.join(self.nyu_depth_root, "depths", split_name),
                os.path.join(self.nyu_depth_root, split_name, "depth"),
            ])

        img_dir = next((p for p in img_candidates if p and os.path.isdir(p)), None)
        depth_dir = next((p for p in depth_candidates if p and os.path.isdir(p)), None)
        return img_dir, depth_dir

    def _index_files_by_stem(self, directory):
        index = {}
        if not directory or not os.path.isdir(directory):
            return index
        for current_root, _, files in os.walk(directory):
            for fname in sorted(files):
                if fname.lower().endswith(self.SUPPORTED_IMG_EXTS):
                    stem = os.path.splitext(fname)[0].lower()
                    index.setdefault(stem, os.path.join(current_root, fname))
        return index

    def _load_depth_meters(self, depth_path, target_wh):
        raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            with Image.open(depth_path) as im:
                raw = np.array(im)
        arr = np.asarray(raw)
        if arr.ndim > 2:
            arr = arr[..., 0]

        depth_m = arr.astype(np.float32)
        if np.issubdtype(arr.dtype, np.integer):
            depth_m = depth_m / self.depth_scale
        elif float(depth_m.max()) > 20.0:
            depth_m = depth_m / self.depth_scale

        depth_m[~np.isfinite(depth_m)] = 0.0
        depth_m[depth_m < 0.0] = 0.0

        out_w, out_h = int(target_wh[0]), int(target_wh[1])
        if (depth_m.shape[1], depth_m.shape[0]) != (out_w, out_h):
            depth_m = cv2.resize(depth_m, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        return depth_m

    def _depth_to_gt_boundaries(self, depth_m):
        """Generate boundary GT masks from depth discontinuities."""
        valid = depth_m > 1e-4
        if int(valid.sum()) == 0:
            return []

        filled = depth_m.copy()
        if int((~valid).sum()) > 0:
            median_val = float(np.median(depth_m[valid]))
            filled[~valid] = median_val

        blur = cv2.GaussianBlur(filled, (5, 5), 0)
        rel_diff = np.abs(filled - blur) / np.maximum(blur, 1e-3)
        jump_mask = ((rel_diff >= self.depth_jump_ratio) & valid).astype(np.uint8)

        gx = cv2.Sobel(filled, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(filled, cv2.CV_32F, 0, 1, ksize=3)
        rel_grad = cv2.magnitude(gx, gy) / np.maximum(blur, 1e-3)
        grad_thresh = max(self.depth_jump_ratio * 0.8, float(np.percentile(rel_grad[valid], 90)))
        grad_mask = ((rel_grad >= grad_thresh) & valid).astype(np.uint8)

        norm_u8 = cv2.normalize(filled, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        canny_d = (cv2.Canny(norm_u8, 40, 120) > 0).astype(np.uint8)

        combined = np.clip(jump_mask + grad_mask + canny_d, 0, 1).astype(np.uint8)
        return [m for m in (jump_mask, grad_mask, combined) if int(m.sum()) > 0]

    def _compute_edge_strength_map(self, method, pil_img, img_uint8, v1_model=None):
        """Return normalized edge strength map in [0.0, 1.0] for threshold-based ODS/OIS/AP evaluation."""
        w, h = pil_img.size
        if method == "v1":
            conf_map = v1_model.patch_filter_all(pil_img)
            arr = np.asarray(conf_map, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.max(axis=-1)
            if arr.shape != (h, w):
                arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
            return np.clip(arr, 0.0, 1.0)

        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        if method == "canny":
            acc = np.zeros((h, w), dtype=np.float32)
            for low, high in ((30, 90), (60, 150), (100, 200)):
                e = cv2.Canny(gray, low, high).astype(np.float32) / 255.0
                acc = np.maximum(acc, e)
            return acc

        if method == "sobel":
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize)
            mag = cv2.magnitude(gx, gy)
            max_v = float(mag.max()) if mag.size > 0 else 0.0
            return (
                np.clip(mag / max_v, 0.0, 1.0)
                if max_v > 0.0
                else np.zeros((h, w), dtype=np.float32)
            )

        if method == "laplacian":
            lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=self.laplacian_ksize)
            abs_lap = np.abs(lap)
            max_v = float(abs_lap.max()) if abs_lap.size > 0 else 0.0
            return (
                np.clip(abs_lap / max_v, 0.0, 1.0)
                if max_v > 0.0
                else np.zeros((h, w), dtype=np.float32)
            )

        return np.zeros((h, w), dtype=np.float32)

    @staticmethod
    def _f1_from_counts(tp, fp, fn):
        p = (tp / (tp + fp)) if (tp + fp) > 0.0 else 0.0
        r = (tp / (tp + fn)) if (tp + fn) > 0.0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        return p, r, f1

    def _image_counts_at_threshold(self, strength_map, gt_dilated_list, gt_list, thresh):
        pred_px = strength_map >= float(thresh)
        tp_sum = 0.0
        fp_sum = 0.0
        fn_sum = 0.0
        best_f1 = 0.0
        best_p = 0.0
        best_r = 0.0

        n_gt = max(1, len(gt_list))
        for gt, gt_d in zip(gt_list, gt_dilated_list):
            gt_px = gt > 0
            gt_d_px = gt_d > 0
            tp = float(np.logical_and(pred_px, gt_d_px).sum())
            fp = float(np.logical_and(pred_px, ~gt_d_px).sum())
            fn = float(np.logical_and(gt_px, ~pred_px).sum())
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn

            p_i, r_i, f1_i = self._f1_from_counts(tp, fp, fn)
            if f1_i > best_f1:
                best_f1 = f1_i
                best_p = p_i
                best_r = r_i

        return tp_sum / n_gt, fp_sum / n_gt, fn_sum / n_gt, best_p, best_r, best_f1

    @staticmethod
    def _compute_ap(precisions, recalls):
        p = np.asarray(precisions, dtype=np.float64)
        r = np.asarray(recalls, dtype=np.float64)
        order = np.argsort(r)
        r_sorted = r[order]
        p_sorted = p[order]
        p_env = np.maximum.accumulate(p_sorted[::-1])[::-1]
        r_ext = np.concatenate(([0.0], r_sorted, [1.0]))
        p_ext = np.concatenate(([p_env[0] if len(p_env) > 0 else 0.0], p_env, [0.0]))
        return float(np.trapezoid(p_ext, r_ext))

    def _compute_summary_for_tol(self, method_records, tol):
        k = len(self.thresholds)
        ods_tp = np.zeros(k, dtype=np.float64)
        ods_fp = np.zeros(k, dtype=np.float64)
        ods_fn = np.zeros(k, dtype=np.float64)

        ois_f1s = []
        ois_ps = []
        ois_rs = []

        for rec in method_records:
            t_stats = rec["by_tol"][tol]
            ods_tp += t_stats["tp"]
            ods_fp += t_stats["fp"]
            ods_fn += t_stats["fn"]

            best_idx = int(np.argmax(t_stats["ois_f1"]))
            ois_f1s.append(t_stats["ois_f1"][best_idx])
            ois_ps.append(t_stats["ois_p"][best_idx])
            ois_rs.append(t_stats["ois_r"][best_idx])

        ods_p_curve = np.zeros(k, dtype=np.float64)
        ods_r_curve = np.zeros(k, dtype=np.float64)
        ods_f1_curve = np.zeros(k, dtype=np.float64)
        for i in range(k):
            p_i, r_i, f1_i = self._f1_from_counts(ods_tp[i], ods_fp[i], ods_fn[i])
            ods_p_curve[i] = p_i
            ods_r_curve[i] = r_i
            ods_f1_curve[i] = f1_i

        best_ods_idx = int(np.argmax(ods_f1_curve))
        return {
            "tolerance": tol,
            "ods_threshold": float(self.thresholds[best_ods_idx]),
            "ods_precision": float(ods_p_curve[best_ods_idx]),
            "ods_recall": float(ods_r_curve[best_ods_idx]),
            "ods_f1": float(ods_f1_curve[best_ods_idx]),
            "ois_precision": float(np.mean(ois_ps)) if ois_ps else 0.0,
            "ois_recall": float(np.mean(ois_rs)) if ois_rs else 0.0,
            "ois_f1": float(np.mean(ois_f1s)) if ois_f1s else 0.0,
            "ap": self._compute_ap(ods_p_curve, ods_r_curve),
        }

    def evaluate_all(self):
        return self.evaluate(methods=self.ALL_METHODS)

    def evaluate(self, methods=None):
        active_methods = self._normalize_methods(methods)
        if not self.nyu_depth_root or not os.path.exists(self.nyu_depth_root):
            print(f"[ERROR] NYU-DEPTH directory not found: {self.nyu_depth_root}")
            return None

        v1_model = None
        if "v1" in active_methods:
            try:
                v1_model = self._load_v1_model()
            except Exception as err:
                print(f"[ERROR] Failed to load V1Filter: {err}")
                return None

        out_dir = os.path.join(self.space_dir, "nyu_depth_eval")
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "nyu_depth_standard_ods_ois.csv")

        per_method_records = {m: [] for m in active_methods}
        csv_rows = []
        missing_depths = 0
        empty_gt_count = 0
        eval_count = 0

        for split_name in self.splits:
            img_dir, depth_dir = self._resolve_split_dirs(split_name)
            if not img_dir or not os.path.isdir(img_dir):
                continue

            img_by_stem = self._index_files_by_stem(img_dir)
            depth_by_stem = self._index_files_by_stem(depth_dir)
            stems = sorted(img_by_stem.keys())

            pbar = tqdm(stems, total=len(stems), desc=f"Eval [{split_name}]", unit="img")
            for stem in pbar:
                img_path = img_by_stem[stem]
                depth_path = depth_by_stem.get(stem)
                if not depth_path or not os.path.exists(depth_path):
                    missing_depths += 1
                    continue

                pil_img = self._resize_width(Image.open(img_path).convert("RGB"))
                w, h = pil_img.size
                img_uint8 = np.array(pil_img, dtype=np.uint8)

                depth_m = self._load_depth_meters(depth_path, target_wh=(w, h))
                gt_list = self._depth_to_gt_boundaries(depth_m)
                if not gt_list:
                    empty_gt_count += 1
                    continue

                gt_dil_by_tol = {}
                for tol in self.tolerances:
                    if tol > 0:
                        k = self._get_ellipse_kernel(tol)
                        gt_dil_by_tol[tol] = [cv2.dilate(g, k, iterations=1) for g in gt_list]
                    else:
                        gt_dil_by_tol[tol] = gt_list

                eval_count += 1
                for m in active_methods:
                    t0 = time.time()
                    strength_map = self._compute_edge_strength_map(
                        m, pil_img, img_uint8, v1_model=v1_model
                    )
                    elapsed = time.time() - t0

                    by_tol = {}
                    for tol in self.tolerances:
                        k_len = len(self.thresholds)
                        tp_arr = np.zeros(k_len, dtype=np.float64)
                        fp_arr = np.zeros(k_len, dtype=np.float64)
                        fn_arr = np.zeros(k_len, dtype=np.float64)
                        ois_p_arr = np.zeros(k_len, dtype=np.float64)
                        ois_r_arr = np.zeros(k_len, dtype=np.float64)
                        ois_f1_arr = np.zeros(k_len, dtype=np.float64)

                        for idx_t, th in enumerate(self.thresholds):
                            tp_v, fp_v, fn_v, p_i, r_i, f1_i = self._image_counts_at_threshold(
                                strength_map, gt_dil_by_tol[tol], gt_list, th
                            )
                            tp_arr[idx_t] = tp_v
                            fp_arr[idx_t] = fp_v
                            fn_arr[idx_t] = fn_v
                            ois_p_arr[idx_t] = p_i
                            ois_r_arr[idx_t] = r_i
                            ois_f1_arr[idx_t] = f1_i

                        by_tol[tol] = {
                            "tp": tp_arr,
                            "fp": fp_arr,
                            "fn": fn_arr,
                            "ois_p": ois_p_arr,
                            "ois_r": ois_r_arr,
                            "ois_f1": ois_f1_arr,
                        }

                    per_method_records[m].append(
                        {"split": split_name, "image": stem, "time_s": elapsed, "by_tol": by_tol}
                    )

            pbar.close()

        if eval_count == 0:
            print(
                f"[WARNING] No samples evaluated (missing_depths={missing_depths}, empty_gt={empty_gt_count})."
            )
            return None

        summary = {
            "count": eval_count,
            "missing_depths": missing_depths,
            "empty_gt": empty_gt_count,
            "tolerances": self.tolerances,
            "tolerance": self.tolerance,
            "thresholds": self.thresholds.tolist(),
            "methods": active_methods,
            "csv_path": csv_path,
        }

        for m in active_methods:
            recs = per_method_records[m]
            avg_t = float(np.mean([r["time_s"] for r in recs])) if recs else 0.0
            m_by_tol = {tol: self._compute_summary_for_tol(recs, tol) for tol in self.tolerances}
            primary = m_by_tol[self.tolerance]
            summary[m] = {
                **primary,
                "avg_time_s": avg_t,
                "by_tol": m_by_tol,
            }

            for tol, st in m_by_tol.items():
                csv_rows.append(
                    {
                        "method": m,
                        "tolerance_px": tol,
                        "num_images": eval_count,
                        "ods_threshold": round(st["ods_threshold"], 4),
                        "ods_precision": round(st["ods_precision"], 4),
                        "ods_recall": round(st["ods_recall"], 4),
                        "ods_f1": round(st["ods_f1"], 4),
                        "ois_precision": round(st["ois_precision"], 4),
                        "ois_recall": round(st["ois_recall"], 4),
                        "ois_f1": round(st["ois_f1"], 4),
                        "ap": round(st["ap"], 4),
                        "avg_time_s": round(avg_t, 4),
                    }
                )

        if csv_rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)

        for tol in self.tolerances:
            print("\n" + "=" * 110)
            print(f"NYU-DEPTH Standard Edge Evaluation (N={eval_count}, tol={tol}px)")
            print("-" * 110)
            print(
                f"{'Method':10s} | {'ODS_F1':8s} | {'ODS_P':8s} | {'ODS_R':8s} | "
                f"{'OIS_F1':8s} | {'OIS_P':8s} | {'OIS_R':8s} | {'AP':8s} | {'Time(s)':8s}"
            )
            print("-" * 110)
            for m in active_methods:
                st = summary[m]["by_tol"][tol]
                avg_t = summary[m]["avg_time_s"]
                label = self.METHOD_LABELS.get(m, m.ljust(9))
                print(
                    f"{label:10s} | {st['ods_f1']:8.4f} | {st['ods_precision']:8.4f} | "
                    f"{st['ods_recall']:8.4f} | {st['ois_f1']:8.4f} | {st['ois_precision']:8.4f} | "
                    f"{st['ois_recall']:8.4f} | {st['ap']:8.4f} | {avg_t:8.4f}"
                )
            print("=" * 110)
        print(f"Saved standard metrics CSV: {os.path.abspath(csv_path)}\n")

        return summary
