import argparse
import csv
import importlib
import os
import sys
import time
import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch
from tqdm import tqdm

from ..core import BoundaryBuilder, V1Filter


class BSDS500Evaluator:
    """BSDS500 edge evaluator with primary ODS/OIS/AP and auxiliary object-shell / Top-k IoU metrics."""

    SUPPORTED_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
    DEFAULT_SPLITS = ("test", "val", "train", "test_eval")
    ALL_METHODS = ("v1", "canny", "sobel", "laplacian", "hed", "pidinet")
    METHOD_LABELS = {
        "v1": "Auroray  ",
        "canny": "Canny    ",
        "sobel": "Sobel    ",
        "laplacian": "Laplacian",
        "hed": "HED      ",
        "pidinet": "PiDiNet  ",
    }

    def __init__(
        self,
        config,
        mat_root=None,
        img_root=None,
        splits=("test",),
        max_samples=None,
        target_width=500,
        tolerance=2,
        num_thresholds=50,
        sobel_ksize=3,
        laplacian_ksize=3,
        top_k_ratios=(0.01, 0.03, 0.05),
        shell_thickness=1,
    ):
        self.config = config
        self.device = getattr(
            config, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.space_dir = getattr(config, "space_dir", "space")
        self.dataset_dir = getattr(config, "dataset_dir", "dataset")

        self.mat_root = getattr(config, "bsds500_mat_dir", mat_root)
        self.img_root = img_root or getattr(config, "bsds500_img_dir", None)
        self.splits = self._normalize_splits(splits)
        self.max_samples = self._normalize_max_samples(max_samples)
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
        self.top_k_ratios = self._normalize_top_k_ratios(top_k_ratios)
        self.default_topk_ratio = (
            0.03 if 0.03 in self.top_k_ratios else self.top_k_ratios[len(self.top_k_ratios) // 2]
        )
        self.shell_thickness = max(1, int(shell_thickness))

        self.boundary_builder = BoundaryBuilder()
        self._kernel_cache = {}
        self._hed_model = None
        self._pidinet_model = None
        self._hed_load_failed = False
        self._pidinet_load_failed = False

        print(
            f"[BSDS500Evaluator] device={self.device} | mat_root={self.mat_root} | "
            f"splits={self.splits} | max_samples={self.max_samples or 'all'} | "
            f"width={self.target_width or 'original'} | tols={self.tolerances}px | "
            f"n_thresh={self.num_thresholds} | topk={self.top_k_ratios}"
        )

    @staticmethod
    def _normalize_max_samples(max_samples):
        if max_samples is None or str(max_samples).strip().lower() in ("", "none", "all"):
            return None
        val = int(max_samples)
        return val if val > 0 else None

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

    @staticmethod
    def _normalize_top_k_ratios(top_k_ratios):
        if top_k_ratios is None:
            return [0.01, 0.03, 0.05]
        if isinstance(top_k_ratios, str):
            raw_items = [p.strip() for p in top_k_ratios.split(",") if p.strip()]
        elif isinstance(top_k_ratios, (list, tuple, set)):
            raw_items = list(top_k_ratios)
        else:
            raw_items = [top_k_ratios]

        parsed = []
        for item in raw_items:
            val = float(item)
            if val > 1.0:
                val = val / 100.0
            if 0.0 < val <= 1.0:
                parsed.append(round(val, 6))
        return sorted(set(parsed)) or [0.01, 0.03, 0.05]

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
            if key in ("v1", "v1filter"):
                key = "v1"
            elif key in ("lap", "laplacian"):
                key = "laplacian"
            elif key in ("pidi", "pidi_net", "pidinet"):
                key = "pidinet"
            if key in self.ALL_METHODS and key not in valid:
                valid.append(key)
        return valid or ["v1", "canny"]

    def _load_v1_model(self):
        t0 = time.time()
        model = V1Filter(self.config).load_pretrained()
        model.eval()
        print(f"V1Filter loaded in {time.time() - t0:.2f}s")
        return model

    @staticmethod
    def _add_sys_path(path):
        if path and os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)

    @staticmethod
    def _extract_state_dict(ckpt_obj):
        if isinstance(ckpt_obj, dict):
            for key in ("state_dict", "model", "net", "weights"):
                if key in ckpt_obj and isinstance(ckpt_obj[key], dict):
                    return ckpt_obj[key]
            return ckpt_obj
        return None

    def _resolve_external_model(self, attr_names, loader_names, ckpt_names):
        """Resolve an external edge model from self or self.config."""
        for obj in (self, self.config):
            if obj is None:
                continue
            for name in attr_names:
                val = getattr(obj, name, None)
                if val is not None and not callable(val):
                    if hasattr(val, "to"):
                        val = val.to(self.device)
                    if hasattr(val, "eval"):
                        val.eval()
                    return val
            for name in loader_names:
                fn = getattr(obj, name, None)
                if callable(fn):
                    model = fn()
                    if model is not None:
                        if hasattr(model, "to"):
                            model = model.to(self.device)
                        if hasattr(model, "eval"):
                            model.eval()
                        return model

        for obj in (self, self.config):
            if obj is None:
                continue
            for name in ckpt_names:
                ckpt = getattr(obj, name, None)
                if ckpt and os.path.exists(ckpt):
                    loaded = torch.load(ckpt, map_location=self.device)
                    if hasattr(loaded, "to"):
                        loaded = loaded.to(self.device)
                    if hasattr(loaded, "eval"):
                        loaded.eval()
                    return loaded
        return None

    def _load_hed_model(self):
        if self._hed_model is not None:
            return self._hed_model
        if self._hed_load_failed:
            return None

        t0 = time.time()
        model = self._resolve_external_model(
            attr_names=("hed_model", "hed"),
            loader_names=("load_hed_model", "build_hed_model", "get_hed_model"),
            ckpt_names=(),
        )
        if model is None:
            weights_dir = getattr(
                self.config, "weights_dir", os.path.join(self.space_dir, "weights")
            )
            external_dir = getattr(
                self.config, "external_dir", os.path.join(self.space_dir, "external")
            )
            hed_dir = getattr(self.config, "hed_repo_dir", None) or os.path.join(
                external_dir, "pytorch-hed"
            )
            ckpt = getattr(self.config, "hed_weights", None) or getattr(
                self.config, "hed_ckpt", None
            )
            if not ckpt:
                for cand in (
                    os.path.join(weights_dir, "network-bsds500.pytorch"),
                    os.path.join(weights_dir, "hed_bsds500.pth"),
                    os.path.join(hed_dir, "network-bsds500.pytorch"),
                ):
                    if os.path.isfile(cand):
                        ckpt = cand
                        break

            if os.path.isdir(hed_dir) and ckpt and os.path.isfile(ckpt):
                self._add_sys_path(hed_dir)
                try:
                    hed_run = importlib.import_module("run")
                    if hasattr(hed_run, "Network"):
                        net = hed_run.Network().to(self.device)
                        raw = torch.load(ckpt, map_location=self.device)
                        sd = self._extract_state_dict(raw)
                        if sd is not None:
                            try:
                                net.load_state_dict(sd, strict=True)
                            except RuntimeError:
                                stripped = {
                                    k.replace("moduleNet", "").replace("module.", "").lstrip("."): v
                                    for k, v in sd.items()
                                }
                                net.load_state_dict(stripped, strict=False)
                        net.eval()
                        model = net
                except Exception as err:
                    print(f"[HED] Failed to load model/weights [{ckpt}]: {err}")
                    model = None

        if model is None:
            self._hed_load_failed = True
        self._hed_model = model
        print(
            f"HED model resolved ({'loaded' if model is not None else 'none'}) "
            f"in {time.time() - t0:.2f}s"
        )
        return self._hed_model

    def _load_pidinet_model(self):
        if self._pidinet_model is not None:
            return self._pidinet_model
        if self._pidinet_load_failed:
            return None

        t0 = time.time()
        model = self._resolve_external_model(
            attr_names=("pidinet_model", "pidinet", "pidi_model"),
            loader_names=("load_pidinet_model", "build_pidinet_model", "get_pidinet_model"),
            ckpt_names=(),
        )
        if model is None:
            weights_dir = getattr(
                self.config, "weights_dir", os.path.join(self.space_dir, "weights")
            )
            external_dir = getattr(
                self.config, "external_dir", os.path.join(self.space_dir, "external")
            )
            pidi_dir = getattr(self.config, "pidinet_repo_dir", None) or os.path.join(
                external_dir, "pidinet"
            )
            ckpt = getattr(self.config, "pidinet_weights", None) or getattr(
                self.config, "pidinet_ckpt", None
            )
            if not ckpt:
                for cand in (
                    os.path.join(weights_dir, "table5_pidinet.pth"),
                    os.path.join(pidi_dir, "trained_models", "table5_pidinet.pth"),
                ):
                    if os.path.isfile(cand):
                        ckpt = cand
                        break

            if os.path.isdir(pidi_dir) and ckpt and os.path.isfile(ckpt):
                self._add_sys_path(pidi_dir)
                try:
                    pidinet_pkg = importlib.import_module("models")
                    pidinet_fn = getattr(pidinet_pkg, "pidinet", None)
                    if callable(pidinet_fn):
                        cfg_val = (
                            getattr(self.config, "pidinet_config", None)
                            or getattr(self.config, "pidinet_model_type", None)
                            or "carv4"
                        )
                        ns = argparse.Namespace(
                            config=cfg_val,
                            sa=bool(getattr(self.config, "pidinet_sa", True)),
                            dil=bool(getattr(self.config, "pidinet_dil", True)),
                        )
                        net = pidinet_fn(ns).to(self.device)
                        raw = torch.load(ckpt, map_location=self.device)
                        sd = self._extract_state_dict(raw)
                        if sd is not None:
                            try:
                                net.load_state_dict(sd, strict=True)
                            except RuntimeError:
                                stripped = {
                                    k.replace("module.", "").replace("net.", ""): v
                                    for k, v in sd.items()
                                }
                                net.load_state_dict(stripped, strict=False)
                        net.eval()
                        model = net
                except Exception as err:
                    print(f"[PiDiNet] Failed to load model/weights [{ckpt}]: {err}")
                    model = None

        if model is None:
            self._pidinet_load_failed = True
        self._pidinet_model = model
        print(
            f"PiDiNet model resolved ({'loaded' if model is not None else 'none'}) "
            f"in {time.time() - t0:.2f}s"
        )
        return self._pidinet_model

    def _predict_deep_edge_map(self, model, pil_img, img_uint8):
        """Return normalized 2D edge strength map in [0.0, 1.0] matching (H, W)."""
        w, h = pil_img.size
        if model is None:
            return np.zeros((h, w), dtype=np.float32)

        pred = None
        if callable(getattr(model, "predict_edge_map", None)):
            pred = model.predict_edge_map(pil_img)
        elif callable(getattr(model, "predict_edge", None)):
            pred = model.predict_edge(pil_img)
        elif callable(getattr(model, "infer", None)):
            pred = model.infer(pil_img)
        elif callable(model):
            x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().unsqueeze(0) / 255.0
            x = x.to(self.device)
            with torch.no_grad():
                out = model(x)
            if isinstance(out, (list, tuple)):
                out = out[-1]
            if isinstance(out, torch.Tensor):
                pred = out.squeeze().detach().cpu().numpy()
            else:
                pred = out

        if pred is None:
            return np.zeros((h, w), dtype=np.float32)

        arr = np.asarray(pred, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] in (1, 3) and arr.shape[1] > 4 and arr.shape[2] > 4:
                arr = arr[0]
            else:
                arr = arr.max(axis=-1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if arr.min() < 0.0 or arr.max() > 1.0:
            arr = 1.0 / (1.0 + np.exp(-np.clip(arr, -20.0, 20.0)))
        if arr.shape != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(arr, 0.0, 1.0)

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

    def _build_image_index(self):
        search_roots = [r for r in (self.img_root, self.dataset_dir, self.mat_root) if r]
        if self.mat_root:
            mat_parent = os.path.dirname(os.path.abspath(self.mat_root))
            for cand in (
                os.path.join(mat_parent, "BSDS500", "data", "images"),
                os.path.join(mat_parent, "BSDS500", "images"),
                os.path.join(mat_parent, "BSDS500_IMG"),
                os.path.join(mat_parent, "images"),
            ):
                if cand not in search_roots:
                    search_roots.append(cand)

        by_split_stem = {}
        by_stem = {}

        for root in search_roots:
            if not os.path.exists(root):
                continue
            for current_root, _, files in os.walk(root):
                rel_parts = os.path.relpath(current_root, root).lower().split(os.sep)
                matched_split = next((sp for sp in self.DEFAULT_SPLITS if sp in rel_parts), None)
                for fname in sorted(files):
                    if not fname.lower().endswith(self.SUPPORTED_IMG_EXTS):
                        continue
                    stem = os.path.splitext(fname)[0].lower()
                    full_path = os.path.join(current_root, fname)
                    by_stem.setdefault(stem, full_path)
                    if matched_split:
                        by_split_stem.setdefault((matched_split, stem), full_path)

        return by_split_stem, by_stem

    def _find_image_for_mat(self, split_name, stem, by_split_stem, by_stem):
        return by_split_stem.get((split_name.lower(), stem.lower())) or by_stem.get(stem.lower())

    @staticmethod
    def _unwrap_scalar(val):
        while isinstance(val, np.ndarray) and val.dtype == object and val.size == 1:
            val = val.item()
        return val

    @classmethod
    def _get_field(cls, item, field_name):
        item = cls._unwrap_scalar(item)
        if item is None:
            return None
        target = field_name.lower()
        if isinstance(item, dict):
            for k, v in item.items():
                if str(k).lower() == target:
                    return cls._unwrap_scalar(v)
        if hasattr(item, "_fieldnames") and item._fieldnames:
            for fn in item._fieldnames:
                if str(fn).lower() == target:
                    return cls._unwrap_scalar(getattr(item, fn))
        if hasattr(item, "dtype") and item.dtype.names:
            for dn in item.dtype.names:
                if str(dn).lower() == target:
                    return cls._unwrap_scalar(item[dn])
        if hasattr(item, field_name):
            return cls._unwrap_scalar(getattr(item, field_name))
        return None

    @classmethod
    def _iter_gt_items(cls, obj):
        obj = cls._unwrap_scalar(obj)
        if obj is None:
            return []
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                return [cls._unwrap_scalar(x) for x in obj.flat if x is not None]
            if obj.dtype.names:
                return [obj[idx] for idx in np.ndindex(obj.shape)]
            return [obj.item()] if obj.ndim == 0 else [obj]
        if isinstance(obj, (list, tuple)):
            return [cls._unwrap_scalar(x) for x in obj if x is not None]
        return [obj]

    @staticmethod
    def _extract_2d_arrays(obj, depth=0, max_depth=2):
        found = []
        if obj is None or depth > max_depth:
            return found
        if isinstance(obj, np.ndarray):
            if obj.ndim == 2 and obj.shape[0] >= 16 and obj.shape[1] >= 16 and obj.dtype != object:
                return [obj]
            if obj.dtype == object:
                for elem in obj.flat:
                    found.extend(BSDS500Evaluator._extract_2d_arrays(elem, depth + 1, max_depth))
        elif isinstance(obj, (list, tuple)):
            for elem in obj:
                found.extend(BSDS500Evaluator._extract_2d_arrays(elem, depth + 1, max_depth))
        return found

    @staticmethod
    def _align_gt_array_to_wh(arr, target_wh):
        out_w, out_h = int(target_wh[0]), int(target_wh[1])
        a = np.asarray(arr)
        if a.ndim > 2:
            a = a[..., 0]
        if a.ndim != 2 or a.shape[0] < 16 or a.shape[1] < 16:
            return None
        if (out_w > out_h and a.shape[0] > a.shape[1]) or (
            out_w < out_h and a.shape[0] < a.shape[1]
        ):
            a = a.T
        return a

    def _boundaries_from_mat(self, mat, target_wh):
        if "groundTruth" not in mat:
            return []
        masks = []
        for item in self._iter_gt_items(mat["groundTruth"]):
            b = self._get_field(item, "Boundaries")
            arrays = (
                [np.asarray(b)]
                if b is not None and np.asarray(b).ndim >= 2
                else self._extract_2d_arrays(b)
            )
            for arr in arrays:
                aligned = self._align_gt_array_to_wh(arr, target_wh)
                if aligned is not None:
                    resized = cv2.resize(
                        (aligned > 0).astype(np.uint8),
                        target_wh,
                        interpolation=cv2.INTER_NEAREST,
                    )
                    masks.append((resized > 0).astype(np.uint8))
        return masks

    def _segmentations_from_mat(self, mat, target_wh):
        """Extract 2D region segmentation label maps from BSDS500 groundTruth."""
        if "groundTruth" not in mat:
            return []
        seg_maps = []
        for item in self._iter_gt_items(mat["groundTruth"]):
            s = self._get_field(item, "Segmentation")
            arrays = (
                [np.asarray(s)]
                if s is not None and np.asarray(s).ndim >= 2
                else self._extract_2d_arrays(s)
            )
            for arr in arrays:
                aligned = self._align_gt_array_to_wh(arr, target_wh)
                if aligned is not None:
                    resized = cv2.resize(
                        aligned.astype(np.int32),
                        target_wh,
                        interpolation=cv2.INTER_NEAREST,
                    )
                    seg_maps.append(resized)
        return seg_maps

    def _build_object_shell_masks(self, gt_list, seg_list):
        """
        Auxiliary metric 1 target: GT boundaries restricted to object segment shells.
        """
        if not gt_list:
            return []
        if not seg_list:
            k_thin = self._get_ellipse_kernel(max(1, self.shell_thickness))
            return [
                np.logical_and(g > 0, cv2.erode(g, k_thin, iterations=1) == 0).astype(np.uint8)
                for g in gt_list
            ]

        shell_kernel = self._get_ellipse_kernel(max(1, self.shell_thickness))
        shell_masks = []
        for idx, gt_b in enumerate(gt_list):
            seg = seg_list[idx] if idx < len(seg_list) else seg_list[-1]
            region_edge = np.zeros_like(gt_b, dtype=np.uint8)
            for label_id in np.unique(seg):
                region = (seg == label_id).astype(np.uint8)
                dil = cv2.dilate(region, shell_kernel, iterations=1)
                ero = cv2.erode(region, shell_kernel, iterations=1)
                edge_i = np.logical_xor(dil > 0, ero > 0)
                region_edge = np.logical_or(region_edge > 0, edge_i).astype(np.uint8)

            shell_support = cv2.dilate(region_edge, shell_kernel, iterations=1) > 0
            restricted = np.logical_and(gt_b > 0, shell_support).astype(np.uint8)
            if restricted.sum() == 0:
                restricted = (region_edge > 0).astype(np.uint8)
            shell_masks.append(restricted)

        return shell_masks

    def _compute_edge_strength_map(
        self, method, pil_img, img_uint8, v1_model=None, hed_model=None, pidinet_model=None
    ):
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

        if method == "hed":
            return self._predict_deep_edge_map(hed_model, pil_img, img_uint8)

        if method == "pidinet":
            return self._predict_deep_edge_map(pidinet_model, pil_img, img_uint8)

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
            return np.clip(mag / max_v, 0.0, 1.0) if max_v > 0.0 else np.zeros((h, w), dtype=np.float32)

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

        tp_avg = tp_sum / n_gt
        fp_avg = fp_sum / n_gt
        fn_avg = fn_sum / n_gt
        return tp_avg, fp_avg, fn_avg, best_p, best_r, best_f1

    def _top_k_contour_mask(self, strength_map, ratio):
        """Extract top-k fraction of pixels from strength_map."""
        flat = strength_map.ravel()
        n_total = flat.size
        if n_total == 0 or float(flat.max()) <= 0.0:
            return np.zeros_like(strength_map, dtype=bool)
        k_count = max(1, min(n_total, int(round(n_total * float(ratio)))))
        kth_val = float(np.partition(flat, n_total - k_count)[n_total - k_count])
        if kth_val <= 0.0:
            pos_idx = np.flatnonzero(flat > 0.0)
            if pos_idx.size == 0:
                return np.zeros_like(strength_map, dtype=bool)
            take = pos_idx[np.argsort(flat[pos_idx])[::-1][:k_count]]
            mask_flat = np.zeros(n_total, dtype=bool)
            mask_flat[take] = True
            return mask_flat.reshape(strength_map.shape)

        strict_above = flat > kth_val
        n_above = int(strict_above.sum())
        if n_above >= k_count:
            return strict_above.reshape(strength_map.shape)

        tie_idx = np.flatnonzero(np.isclose(flat, kth_val, atol=1e-7))
        need = min(len(tie_idx), k_count - n_above)
        mask_flat = strict_above.copy()
        if need > 0:
            mask_flat[tie_idx[:need]] = True
        return mask_flat.reshape(strength_map.shape)

    def _image_topk_contour_iou(self, strength_map, gt_dilated_list, ratio):
        """
        Auxiliary metric 2: Top-k Contour IoU.
        Measures IoU between top-k strongest contour pixels and tolerance-dilated GT contours.
        """
        pred_topk = self._top_k_contour_mask(strength_map, ratio)
        if not gt_dilated_list:
            return 0.0

        ious = []
        for gt_d in gt_dilated_list:
            gt_d_px = gt_d > 0
            inter = float(np.logical_and(pred_topk, gt_d_px).sum())
            union = float(np.logical_or(pred_topk, gt_d_px).sum())
            ious.append((inter / union) if union > 0.0 else 0.0)
        return float(np.mean(ious)) if ious else 0.0

    @staticmethod
    def _compute_ap(precisions, recalls):
        """Compute Average Precision from (precision, recall) pairs across thresholds."""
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
        """Compute primary ODS/OIS/AP + auxiliary object-shell & Top-k Contour IoU metrics."""
        k = len(self.thresholds)
        ods_tp = np.zeros(k, dtype=np.float64)
        ods_fp = np.zeros(k, dtype=np.float64)
        ods_fn = np.zeros(k, dtype=np.float64)

        shell_tp = np.zeros(k, dtype=np.float64)
        shell_fp = np.zeros(k, dtype=np.float64)
        shell_fn = np.zeros(k, dtype=np.float64)

        ois_f1s, ois_ps, ois_rs = [], [], []
        shell_ois_f1s, shell_ois_ps, shell_ois_rs = [], [], []
        topk_ious_by_ratio = {r: [] for r in self.top_k_ratios}

        for rec in method_records:
            t_stats = rec["by_tol"][tol]
            ods_tp += t_stats["tp"]
            ods_fp += t_stats["fp"]
            ods_fn += t_stats["fn"]

            shell_tp += t_stats["shell_tp"]
            shell_fp += t_stats["shell_fp"]
            shell_fn += t_stats["shell_fn"]

            best_idx = int(np.argmax(t_stats["ois_f1"]))
            ois_f1s.append(t_stats["ois_f1"][best_idx])
            ois_ps.append(t_stats["ois_p"][best_idx])
            ois_rs.append(t_stats["ois_r"][best_idx])

            best_shell_idx = int(np.argmax(t_stats["shell_ois_f1"]))
            shell_ois_f1s.append(t_stats["shell_ois_f1"][best_shell_idx])
            shell_ois_ps.append(t_stats["shell_ois_p"][best_shell_idx])
            shell_ois_rs.append(t_stats["shell_ois_r"][best_shell_idx])

            for r in self.top_k_ratios:
                topk_ious_by_ratio[r].append(t_stats["topk_iou"][r])

        ods_p_curve = np.zeros(k, dtype=np.float64)
        ods_r_curve = np.zeros(k, dtype=np.float64)
        ods_f1_curve = np.zeros(k, dtype=np.float64)

        shell_p_curve = np.zeros(k, dtype=np.float64)
        shell_r_curve = np.zeros(k, dtype=np.float64)
        shell_f1_curve = np.zeros(k, dtype=np.float64)

        for i in range(k):
            p_i, r_i, f1_i = self._f1_from_counts(ods_tp[i], ods_fp[i], ods_fn[i])
            ods_p_curve[i] = p_i
            ods_r_curve[i] = r_i
            ods_f1_curve[i] = f1_i

            sp_i, sr_i, sf1_i = self._f1_from_counts(shell_tp[i], shell_fp[i], shell_fn[i])
            shell_p_curve[i] = sp_i
            shell_r_curve[i] = sr_i
            shell_f1_curve[i] = sf1_i

        best_ods_idx = int(np.argmax(ods_f1_curve))
        ods_thresh = float(self.thresholds[best_ods_idx])
        ods_p = float(ods_p_curve[best_ods_idx])
        ods_r = float(ods_r_curve[best_ods_idx])
        ods_f1 = float(ods_f1_curve[best_ods_idx])

        ois_f1 = float(np.mean(ois_f1s)) if ois_f1s else 0.0
        ois_p = float(np.mean(ois_ps)) if ois_ps else 0.0
        ois_r = float(np.mean(ois_rs)) if ois_rs else 0.0
        ap = self._compute_ap(ods_p_curve, ods_r_curve)

        best_shell_idx = int(np.argmax(shell_f1_curve))
        shell_ods_f1 = float(shell_f1_curve[best_shell_idx])
        shell_ods_p = float(shell_p_curve[best_shell_idx])
        shell_ods_r = float(shell_r_curve[best_shell_idx])
        shell_ois_f1 = float(np.mean(shell_ois_f1s)) if shell_ois_f1s else 0.0
        shell_ois_p = float(np.mean(shell_ois_ps)) if shell_ois_ps else 0.0
        shell_ois_r = float(np.mean(shell_ois_rs)) if shell_ois_rs else 0.0

        topk_summary = {
            r: float(np.mean(vals)) if vals else 0.0 for r, vals in topk_ious_by_ratio.items()
        }
        primary_topk_iou = topk_summary.get(self.default_topk_ratio, 0.0)

        return {
            "tolerance": tol,
            "ods_threshold": ods_thresh,
            "ods_precision": ods_p,
            "ods_recall": ods_r,
            "ods_f1": ods_f1,
            "ois_precision": ois_p,
            "ois_recall": ois_r,
            "ois_f1": ois_f1,
            "ap": ap,
            "shell_ods_f1": shell_ods_f1,
            "shell_ods_precision": shell_ods_p,
            "shell_ods_recall": shell_ods_r,
            "shell_ois_f1": shell_ois_f1,
            "shell_ois_precision": shell_ois_p,
            "shell_ois_recall": shell_ois_r,
            "topk_contour_iou": primary_topk_iou,
            "topk_contour_ious": topk_summary,
        }

    def evaluate_all(self, max_samples=None):
        return self.evaluate(methods=self.ALL_METHODS, max_samples=max_samples)

    def evaluate(self, methods=None, max_samples=None):
        active_methods = self._normalize_methods(methods)
        limit = (
            self._normalize_max_samples(max_samples)
            if max_samples is not None
            else self.max_samples
        )

        if not self.mat_root or not os.path.exists(self.mat_root):
            print(f"[ERROR] MAT directory not found: {self.mat_root}")
            return None

        v1_model = None
        if "v1" in active_methods:
            try:
                v1_model = self._load_v1_model()
            except Exception as err:
                print(f"[ERROR] Failed to load V1Filter: {err}")
                return None

        hed_model = self._load_hed_model() if "hed" in active_methods else None
        pidinet_model = self._load_pidinet_model() if "pidinet" in active_methods else None

        by_split_stem, by_stem = self._build_image_index()
        if not by_stem:
            print("[WARNING] No source images found.")
            return None

        out_dir = os.path.join(self.space_dir, "bsds500_eval")
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "bsds500_standard_ods_ois.csv")

        per_method_records = {m: [] for m in active_methods}
        csv_rows = []
        missing_imgs = 0
        empty_gt_count = 0
        eval_count = 0
        reached_limit = False

        for split_name in self.splits:
            if reached_limit:
                break
            split_dir = os.path.join(self.mat_root, split_name)
            if not os.path.isdir(split_dir):
                continue

            mat_files = sorted(f for f in os.listdir(split_dir) if f.lower().endswith(".mat"))
            if limit is not None:
                mat_files = mat_files[: max(0, limit - eval_count)]

            pbar = tqdm(mat_files, total=len(mat_files), desc=f"Eval [{split_name}]", unit="img")
            for fname in pbar:
                if limit is not None and eval_count >= limit:
                    reached_limit = True
                    break

                stem = os.path.splitext(fname)[0]
                mat_path = os.path.join(split_dir, fname)
                img_path = self._find_image_for_mat(split_name, stem, by_split_stem, by_stem)
                if not img_path or not os.path.exists(img_path):
                    missing_imgs += 1
                    continue

                pil_img = self._resize_width(Image.open(img_path).convert("RGB"))
                w, h = pil_img.size
                img_uint8 = np.array(pil_img, dtype=np.uint8)

                mat = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
                gt_list = self._boundaries_from_mat(mat, target_wh=(w, h))
                if not gt_list:
                    empty_gt_count += 1
                    continue

                seg_list = self._segmentations_from_mat(mat, target_wh=(w, h))
                shell_gt_list = self._build_object_shell_masks(gt_list, seg_list)

                gt_dil_by_tol = {}
                shell_dil_by_tol = {}
                for tol in self.tolerances:
                    if tol > 0:
                        k = self._get_ellipse_kernel(tol)
                        gt_dil_by_tol[tol] = [cv2.dilate(g, k, iterations=1) for g in gt_list]
                        shell_dil_by_tol[tol] = [
                            cv2.dilate(s, k, iterations=1) for s in shell_gt_list
                        ]
                    else:
                        gt_dil_by_tol[tol] = gt_list
                        shell_dil_by_tol[tol] = shell_gt_list

                eval_count += 1
                for m in active_methods:
                    t0 = time.time()
                    strength_map = self._compute_edge_strength_map(
                        m,
                        pil_img,
                        img_uint8,
                        v1_model=v1_model,
                        hed_model=hed_model,
                        pidinet_model=pidinet_model,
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

                        shell_tp_arr = np.zeros(k_len, dtype=np.float64)
                        shell_fp_arr = np.zeros(k_len, dtype=np.float64)
                        shell_fn_arr = np.zeros(k_len, dtype=np.float64)
                        shell_ois_p_arr = np.zeros(k_len, dtype=np.float64)
                        shell_ois_r_arr = np.zeros(k_len, dtype=np.float64)
                        shell_ois_f1_arr = np.zeros(k_len, dtype=np.float64)

                        for idx_t, th in enumerate(self.thresholds):
                            tp_v, fp_v, fn_v, p_i, r_i, f1_i = self._image_counts_at_threshold(
                                strength_map,
                                gt_dil_by_tol[tol],
                                gt_list,
                                th,
                            )
                            tp_arr[idx_t] = tp_v
                            fp_arr[idx_t] = fp_v
                            fn_arr[idx_t] = fn_v
                            ois_p_arr[idx_t] = p_i
                            ois_r_arr[idx_t] = r_i
                            ois_f1_arr[idx_t] = f1_i

                            stp_v, sfp_v, sfn_v, sp_i, sr_i, sf1_i = self._image_counts_at_threshold(
                                strength_map,
                                shell_dil_by_tol[tol],
                                shell_gt_list,
                                th,
                            )
                            shell_tp_arr[idx_t] = stp_v
                            shell_fp_arr[idx_t] = sfp_v
                            shell_fn_arr[idx_t] = sfn_v
                            shell_ois_p_arr[idx_t] = sp_i
                            shell_ois_r_arr[idx_t] = sr_i
                            shell_ois_f1_arr[idx_t] = sf1_i

                        topk_by_ratio = {
                            r: self._image_topk_contour_iou(strength_map, gt_dil_by_tol[tol], r)
                            for r in self.top_k_ratios
                        }

                        by_tol[tol] = {
                            "tp": tp_arr,
                            "fp": fp_arr,
                            "fn": fn_arr,
                            "ois_p": ois_p_arr,
                            "ois_r": ois_r_arr,
                            "ois_f1": ois_f1_arr,
                            "shell_tp": shell_tp_arr,
                            "shell_fp": shell_fp_arr,
                            "shell_fn": shell_fn_arr,
                            "shell_ois_p": shell_ois_p_arr,
                            "shell_ois_r": shell_ois_r_arr,
                            "shell_ois_f1": shell_ois_f1_arr,
                            "topk_iou": topk_by_ratio,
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
            "max_samples": limit,
            "missing_images": missing_imgs,
            "empty_gt": empty_gt_count,
            "tolerances": self.tolerances,
            "tolerance": self.tolerance,
            "thresholds": self.thresholds.tolist(),
            "top_k_ratios": self.top_k_ratios,
            "default_topk_ratio": self.default_topk_ratio,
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
                row = {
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
                    "shell_ods_f1": round(st["shell_ods_f1"], 4),
                    "shell_ods_precision": round(st["shell_ods_precision"], 4),
                    "shell_ods_recall": round(st["shell_ods_recall"], 4),
                    "shell_ois_f1": round(st["shell_ois_f1"], 4),
                    "shell_ois_precision": round(st["shell_ois_precision"], 4),
                    "shell_ois_recall": round(st["shell_ois_recall"], 4),
                    "topk_contour_iou": round(st["topk_contour_iou"], 4),
                    "avg_time_s": round(avg_t, 4),
                }
                for r in self.top_k_ratios:
                    pct_tag = f"top{int(round(r * 100))}"
                    row[f"{pct_tag}_contour_iou"] = round(st["topk_contour_ious"][r], 4)
                csv_rows.append(row)

        if csv_rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
                writer.writeheader()
                writer.writerows(csv_rows)

        topk_col_name = f"Top{int(round(self.default_topk_ratio * 100))}_IoU"
        for tol in self.tolerances:
            print("\n" + "=" * 158)
            print(
                f"BSDS500 Edge Evaluation (N={eval_count}, tol={tol}px) | "
                f"Primary: ODS/OIS/AP | Aux1: ObjShell F1/P/R | Aux2: {topk_col_name}"
            )
            print("-" * 158)
            print(
                f"{'Method':10s} | {'ODS_F1':8s} | {'ODS_P':8s} | {'ODS_R':8s} | "
                f"{'OIS_F1':8s} | {'OIS_P':8s} | {'OIS_R':8s} | {'AP':8s} | "
                f"{'Shell_F1':8s} | {'Shell_P':8s} | {topk_col_name:8s} | {'Time(s)':8s}"
            )
            print("-" * 158)
            for m in active_methods:
                st = summary[m]["by_tol"][tol]
                avg_t = summary[m]["avg_time_s"]
                label = self.METHOD_LABELS.get(m, m.ljust(9))
                print(
                    f"{label:10s} | {st['ods_f1']:8.4f} | {st['ods_precision']:8.4f} | "
                    f"{st['ods_recall']:8.4f} | {st['ois_f1']:8.4f} | {st['ois_precision']:8.4f} | "
                    f"{st['ois_recall']:8.4f} | {st['ap']:8.4f} | {st['shell_ods_f1']:8.4f} | "
                    f"{st['shell_ods_precision']:8.4f} | {st['topk_contour_iou']:8.4f} | {avg_t:8.4f}"
                )
            print("=" * 158)
        print(f"Saved metrics CSV: {os.path.abspath(csv_path)}\n")

        return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="BSDS500 edge evaluation (ODS/OIS/AP + Object-Shell F1/P + Top-k Contour IoU)."
    )
    parser.add_argument(
        "--splits", "--split", dest="splits", default="test", help="Comma-separated splits"
    )
    parser.add_argument(
        "--max-samples",
        "--num-samples",
        "--n",
        dest="max_samples",
        type=int,
        default=None,
        help="Number of samples to evaluate (default: all)",
    )
    parser.add_argument(
        "--methods",
        default="v1,canny",
        help="Comma-separated methods: v1,canny,sobel,laplacian,hed,pidinet",
    )
    parser.add_argument("--mat-root", default=None, help="Override BSDS500 .mat directory")
    parser.add_argument("--img-root", default=None, help="Override BSDS500 image directory")
    parser.add_argument("--width", "--target-width", dest="target_width", type=int, default=500)
    parser.add_argument("--tolerance", default="2", help="Comma-separated pixel tolerances")
    parser.add_argument(
        "--num-thresholds", type=int, default=50, help="Number of thresholds for ODS/OIS/AP"
    )
    parser.add_argument(
        "--top-k",
        "--topk",
        dest="top_k_ratios",
        default="0.01,0.03,0.05",
        help="Comma-separated top-k ratios (e.g. 0.01,0.03,0.05) for Top-k Contour IoU",
    )
    parser.add_argument(
        "--shell-thickness",
        type=int,
        default=1,
        help="Shell thickness in pixels for GT object-shell restriction",
    )
    return parser.parse_args(argv)
