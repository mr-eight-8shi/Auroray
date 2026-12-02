import csv
import os
import time
import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch
from tqdm import tqdm

from ..core import BoundaryBuilder, V1Filter


class BIPEDEvaluator:
    """Standard BIPED edge evaluator computing ODS, OIS, Precision/Recall, and AP."""

    SUPPORTED_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
    SUPPORTED_GT_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".mat")
    DEFAULT_SPLITS = ("test", "train")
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
        biped_root=None,
        img_root=None,
        gt_root=None,
        splits=("test",),
        target_width=500,
        tolerance=2,
        num_thresholds=50,
        sobel_ksize=3,
        laplacian_ksize=3,
    ):
        self.config = config
        self.device = getattr(
            config, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.space_dir = getattr(config, "space_dir", "space")
        self.dataset_dir = getattr(config, "dataset_dir", "dataset")

        self.biped_root = (
            biped_root
            or getattr(config, "biped_dir", None)
            or getattr(config, "biped_root", None)
            or os.path.join(self.dataset_dir, "BIPED")
        )
        self.img_root = img_root or getattr(config, "biped_img_dir", None)
        self.gt_root = (
            gt_root
            or getattr(config, "biped_gt_dir", None)
            or getattr(config, "biped_edge_dir", None)
        )

        self.splits = self._normalize_splits(splits)
        self.target_width = (
            None if target_width is None or int(target_width) <= 0 else int(target_width)
        )
        self.tolerances = self._normalize_tolerances(tolerance)
        self.tolerance = self.tolerances[0]
        self.num_thresholds = max(9, int(num_thresholds))
        self.thresholds = np.linspace(0.02, 0.98, self.num_thresholds, dtype=np.float32)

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
            f"[BIPEDEvaluator] device={self.device} | biped_root={self.biped_root} | "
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
            return ["test"]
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

    def _candidate_split_dirs(self, kind, split_name):
        base = self.img_root if kind == "imgs" else self.gt_root
        roots = []
        if base:
            roots.append(base)
        if self.biped_root:
            roots.append(os.path.join(self.biped_root, "edges", kind, split_name, "rgbr"))
            roots.append(os.path.join(self.biped_root, "edges", kind, split_name))
            roots.append(os.path.join(self.biped_root, kind, split_name, "rgbr"))
            roots.append(os.path.join(self.biped_root, kind, split_name))

        found = []
        for r in roots:
            if not r or not os.path.exists(r):
                continue
            sp_sub = os.path.join(r, split_name)
            if os.path.isdir(sp_sub):
                found.append(sp_sub)
            else:
                found.append(r)

        deduped = []
        for d in found:
            d_abs = os.path.abspath(d)
            if d_abs not in deduped and os.path.exists(d_abs):
                deduped.append(d_abs)
        return deduped

    def _collect_samples_for_split(self, split_name):
        img_dirs = self._candidate_split_dirs("imgs", split_name)
        gt_dirs = self._candidate_split_dirs("edge_maps", split_name)

        imgs_by_stem = {}
        for root in img_dirs:
            for current_root, _, files in os.walk(root):
                for fname in sorted(files):
                    if not fname.lower().endswith(self.SUPPORTED_IMG_EXTS):
                        continue
                    stem = os.path.splitext(fname)[0].lower()
                    imgs_by_stem.setdefault(stem, os.path.join(current_root, fname))

        gts_by_stem = {}
        for root in gt_dirs:
            for current_root, _, files in os.walk(root):
                for fname in sorted(files):
                    if not fname.lower().endswith(self.SUPPORTED_GT_EXTS):
                        continue
                    stem = os.path.splitext(fname)[0].lower()
                    gts_by_stem.setdefault(stem, os.path.join(current_root, fname))

        all_stems = sorted(set(imgs_by_stem.keys()) | set(gts_by_stem.keys()))
        return [(stem, imgs_by_stem.get(stem), gts_by_stem.get(stem)) for stem in all_stems]

    @staticmethod
    def _unwrap_scalar(val):
        while isinstance(val, np.ndarray) and val.dtype == object and val.size == 1:
            val = val.item()
        return val

    @classmethod
    def _extract_2d_arrays_from_mat(cls, obj, depth=0, max_depth=3):
        found = []
        if obj is None or depth > max_depth:
            return found
        obj = cls._unwrap_scalar(obj)
        if isinstance(obj, np.ndarray):
            if obj.ndim == 2 and obj.shape[0] >= 16 and obj.shape[1] >= 16 and obj.dtype != object:
                return [obj]
            if obj.dtype == object:
                for elem in obj.flat:
                    found.extend(cls._extract_2d_arrays_from_mat(elem, depth + 1, max_depth))
        elif isinstance(obj, (list, tuple)):
            for elem in obj:
                found.extend(cls._extract_2d_arrays_from_mat(elem, depth + 1, max_depth))
        return found

    @staticmethod
    def _align_array_to_wh(arr, target_wh):
        out_w, out_h = int(target_wh[0]), int(target_wh[1])
        a = np.asarray(arr)
        if a.ndim > 2:
            a = a[..., 0]
        if a.ndim != 2 or a.shape[0] < 8 or a.shape[1] < 8:
            return None
        if (out_w > out_h and a.shape[0] > a.shape[1]) or (
            out_w < out_h and a.shape[0] < a.shape[1]
        ):
            a = a.T
        return a

    def load_gt_boundaries(self, gt_path, target_wh):
        if not gt_path or not os.path.exists(gt_path):
            return []

        if gt_path.lower().endswith(".mat"):
            mat = loadmat(gt_path, struct_as_record=False, squeeze_me=True)
            candidates = []
            for key in ("groundTruth", "boundaries", "edge", "edges", "gt", "edge_map", "mask"):
                if key in mat:
                    candidates.extend(self._extract_2d_arrays_from_mat(mat[key]))
            if not candidates:
                for k, v in mat.items():
                    if not k.startswith("__"):
                        candidates.extend(self._extract_2d_arrays_from_mat(v))
            masks = []
            for arr in candidates:
                aligned = self._align_array_to_wh(arr, target_wh)
                if aligned is not None:
                    resized = cv2.resize(
                        (aligned > 0).astype(np.uint8),
                        target_wh,
                        interpolation=cv2.INTER_NEAREST,
                    )
                    masks.append((resized > 0).astype(np.uint8))
            return masks

        raw = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            pil_gt = Image.open(gt_path).convert("L")
            raw = np.array(pil_gt, dtype=np.uint8)
        if raw.ndim == 3:
            raw = (
                raw[..., 0]
                if raw.shape[2] == 1
                else cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            )

        aligned = self._align_array_to_wh(raw, target_wh)
        if aligned is None:
            return []
        resized = cv2.resize(
            (aligned > 0).astype(np.uint8), target_wh, interpolation=cv2.INTER_NEAREST
        )
        return [(resized > 0).astype(np.uint8)]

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
        if not self.biped_root or not os.path.exists(self.biped_root):
            print(f"[ERROR] BIPED directory not found: {self.biped_root}")
            return None

        v1_model = None
        if "v1" in active_methods:
            try:
                v1_model = self._load_v1_model()
            except Exception as err:
                print(f"[ERROR] Failed to load V1Filter: {err}")
                return None

        out_dir = os.path.join(self.space_dir, "biped_eval")
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "biped_standard_ods_ois.csv")

        per_method_records = {m: [] for m in active_methods}
        csv_rows = []
        missing_imgs = 0
        empty_gt_count = 0
        eval_count = 0

        for split_name in self.splits:
            samples = self._collect_samples_for_split(split_name)
            if not samples:
                continue

            pbar = tqdm(samples, total=len(samples), desc=f"Eval [{split_name}]", unit="img")
            for stem, img_path, gt_path in pbar:
                if not img_path or not os.path.exists(img_path):
                    missing_imgs += 1
                    continue

                pil_img = self._resize_width(Image.open(img_path).convert("RGB"))
                w, h = pil_img.size
                img_uint8 = np.array(pil_img, dtype=np.uint8)

                gt_list = self.load_gt_boundaries(gt_path, target_wh=(w, h))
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
                f"[WARNING] No samples evaluated (missing={missing_imgs}, empty_gt={empty_gt_count})."
            )
            return None

        summary = {
            "count": eval_count,
            "missing_images": missing_imgs,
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
            print(f"BIPED Standard Edge Evaluation (N={eval_count}, tol={tol}px)")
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