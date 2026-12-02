import argparse
import copy
import importlib
import os
import sys
import time
import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from .bsds500_evaluator import BSDS500Evaluator


class ExecutionSpeedBenchmark:
    """Benchmark execution speed and model sizes across CPU and GPU."""

    SUPPORTED_METHODS = ("v1", "canny", "sobel", "laplacian", "hed", "pidinet")
    DEEP_METHODS = ("hed", "pidinet")

    def __init__(
        self,
        evaluator: BSDS500Evaluator,
        warmup_runs: int = 2,
        repeats: int = 5,
        sync_cuda: bool = True,
        edge_threshold: float = 0.5,
    ):
        self.evaluator = evaluator
        self.warmup_runs = max(0, int(warmup_runs))
        self.repeats = max(1, int(repeats))
        self.sync_cuda = bool(sync_cuda)
        self.edge_threshold = float(edge_threshold)
        self._v1_cache = {}
        self._hed_cache = {}
        self._pidinet_cache = {}
        self._model_size_cache = {}

    @staticmethod
    def _resolve_device(device_mode: str) -> torch.device:
        mode = str(device_mode).strip().lower()
        if mode in ("cuda", "gpu"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA/GPU is requested, but torch.cuda.is_available() is False.")
            return torch.device("cuda")
        if mode == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unsupported device_mode: {device_mode} (use 'cpu' or 'cuda'/'gpu')")

    def _sync(self, device: torch.device) -> None:
        if self.sync_cuda and device.type == "cuda":
            torch.cuda.synchronize(device)

    @staticmethod
    def _add_sys_path(path: str) -> None:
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

    @staticmethod
    def _compute_model_size_info(model, label: str, weight_path: str = None) -> dict:
        if model is None or not hasattr(model, "parameters"):
            return {
                "label": label,
                "available": False,
                "total_params": 0,
                "trainable_params": 0,
                "buffer_elems": 0,
                "tensor_size_mb": 0.0,
                "weight_file": weight_path,
                "weight_file_mb": (
                    round(os.path.getsize(weight_path) / (1024 ** 2), 3)
                    if weight_path and os.path.isfile(weight_path)
                    else None
                ),
            }

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        buffer_elems = sum(b.numel() for b in model.buffers()) if hasattr(model, "buffers") else 0

        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_bytes = (
            sum(b.numel() * b.element_size() for b in model.buffers())
            if hasattr(model, "buffers")
            else 0
        )
        tensor_size_mb = (param_bytes + buffer_bytes) / (1024 ** 2)
        weight_mb = (
            os.path.getsize(weight_path) / (1024 ** 2)
            if weight_path and os.path.isfile(weight_path)
            else None
        )

        return {
            "label": label,
            "available": True,
            "total_params": int(total_params),
            "trainable_params": int(trainable_params),
            "buffer_elems": int(buffer_elems),
            "tensor_size_mb": round(float(tensor_size_mb), 3),
            "weight_file": weight_path if weight_path and os.path.isfile(weight_path) else None,
            "weight_file_mb": round(float(weight_mb), 3) if weight_mb is not None else None,
        }

    def _print_model_size_summary(self, model_sizes: dict) -> None:
        print("\n[Model Size Summary]")
        for key in ("v1", "hed", "pidinet"):
            info = model_sizes.get(key)
            if not info:
                continue
            label = info.get("label", key.upper())
            if not info.get("available"):
                print(f"  • {label:8s}: unavailable")
                continue
            ckpt_str = (
                f", file={info['weight_file_mb']:.3f} MB ({os.path.basename(info['weight_file'])})"
                if info.get("weight_file_mb") is not None
                else ""
            )
            print(
                f"  • {label:8s}: params={info['total_params']:,} "
                f"(trainable={info['trainable_params']:,}), "
                f"tensor={info['tensor_size_mb']:.3f} MB{ckpt_str}"
            )

    def _get_v1_model_for_device(self, device: torch.device):
        key = str(device)
        if key in self._v1_cache:
            return self._v1_cache[key]

        cfg_copy = copy.copy(self.evaluator.config)
        cfg_copy.device = device
        from ..core import V1Filter

        model = V1Filter(cfg_copy).load_pretrained()
        model.to(device)
        model.eval()
        self._v1_cache[key] = model

        ckpt = getattr(cfg_copy, "v1_weights", None) or getattr(cfg_copy, "weights_path", None)
        self._model_size_cache["v1"] = self._compute_model_size_info(
            model, label="Auroray", weight_path=ckpt
        )
        return model

    def _resolve_external_or_attr_model(self, attr_names, loader_names, device: torch.device):
        for obj in (self.evaluator, self.evaluator.config):
            if obj is None:
                continue
            for name in attr_names:
                val = getattr(obj, name, None)
                if val is not None and not callable(val):
                    if hasattr(val, "to"):
                        val = val.to(device)
                    if hasattr(val, "eval"):
                        val.eval()
                    return val
            for name in loader_names:
                fn = getattr(obj, name, None)
                if callable(fn):
                    model = fn()
                    if model is not None:
                        if hasattr(model, "to"):
                            model = model.to(device)
                        if hasattr(model, "eval"):
                            model.eval()
                        return model
        return None

    def _get_hed_model_for_device(self, device: torch.device):
        key = str(device)
        if key in self._hed_cache:
            return self._hed_cache[key]

        cfg = self.evaluator.config
        space_dir = getattr(cfg, "space_dir", "./")
        weights_dir = getattr(cfg, "weights_dir", os.path.join(space_dir, "weights"))
        external_dir = getattr(cfg, "external_dir", os.path.join(space_dir, "external"))

        ckpt = getattr(cfg, "hed_weights", None) or getattr(cfg, "hed_ckpt", None)
        if not ckpt:
            for cand in (
                os.path.join(weights_dir, "network-bsds500.pytorch"),
                os.path.join(weights_dir, "hed_bsds500.pth"),
                os.path.join(external_dir, "pytorch-hed", "network-bsds500.pytorch"),
            ):
                if os.path.isfile(cand):
                    ckpt = cand
                    break

        model = self._resolve_external_or_attr_model(
            attr_names=("hed_model", "hed"),
            loader_names=("load_hed_model", "build_hed_model"),
            device=device,
        )

        if model is None:
            hed_dir = getattr(cfg, "hed_repo_dir", None) or os.path.join(
                external_dir, "pytorch-hed"
            )
            if os.path.isdir(hed_dir) and ckpt and os.path.isfile(ckpt):
                self._add_sys_path(hed_dir)
                try:
                    hed_run = importlib.import_module("run")
                    if hasattr(hed_run, "Network"):
                        net = hed_run.Network().to(device)
                        raw = torch.load(ckpt, map_location=device)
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
                    print(f"[SpeedBenchmark][HED] Failed to load model: {err}")
                    model = None

        self._hed_cache[key] = model
        if (
            "hed" not in self._model_size_cache
            or not self._model_size_cache["hed"].get("available")
        ):
            self._model_size_cache["hed"] = self._compute_model_size_info(
                model, label="HED", weight_path=ckpt
            )
        return model

    def _get_pidinet_model_for_device(self, device: torch.device):
        key = str(device)
        if key in self._pidinet_cache:
            return self._pidinet_cache[key]

        cfg = self.evaluator.config
        space_dir = getattr(cfg, "space_dir", "./")
        weights_dir = getattr(cfg, "weights_dir", os.path.join(space_dir, "weights"))
        external_dir = getattr(cfg, "external_dir", os.path.join(space_dir, "external"))

        ckpt = getattr(cfg, "pidinet_weights", None) or getattr(cfg, "pidinet_ckpt", None)
        if not ckpt:
            for cand in (
                os.path.join(weights_dir, "table5_pidinet.pth"),
                os.path.join(external_dir, "pidinet", "trained_models", "table5_pidinet.pth"),
            ):
                if os.path.isfile(cand):
                    ckpt = cand
                    break

        model = self._resolve_external_or_attr_model(
            attr_names=("pidinet_model", "pidinet", "pidi_model"),
            loader_names=("load_pidinet_model", "build_pidinet_model"),
            device=device,
        )

        if model is None:
            pidi_dir = getattr(cfg, "pidinet_repo_dir", None) or os.path.join(
                external_dir, "pidinet"
            )
            if os.path.isdir(pidi_dir) and ckpt and os.path.isfile(ckpt):
                self._add_sys_path(pidi_dir)
                try:
                    pidinet_pkg = importlib.import_module("models")
                    pidinet_fn = getattr(pidinet_pkg, "pidinet", None)
                    if callable(pidinet_fn):
                        cfg_val = (
                            getattr(cfg, "pidinet_config", None)
                            or getattr(cfg, "pidinet_model_type", None)
                            or "carv4"
                        )
                        ns = argparse.Namespace(
                            config=cfg_val,
                            sa=bool(getattr(cfg, "pidinet_sa", True)),
                            dil=bool(getattr(cfg, "pidinet_dil", True)),
                        )
                        net = pidinet_fn(ns).to(device)
                        raw = torch.load(ckpt, map_location=device)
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
                    print(f"[SpeedBenchmark][PiDiNet] Failed to load model: {err}")
                    model = None

        self._pidinet_cache[key] = model
        if (
            "pidinet" not in self._model_size_cache
            or not self._model_size_cache["pidinet"].get("available")
        ):
            self._model_size_cache["pidinet"] = self._compute_model_size_info(
                model, label="PiDiNet", weight_path=ckpt
            )
        return model

    def _run_deep_edge_method(self, model, img_uint8: np.ndarray, device: torch.device):
        H, W, _ = img_uint8.shape
        if model is None:
            return np.zeros((H, W), dtype=np.uint8)

        x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        x = x.to(device)
        with torch.inference_mode():
            out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        if isinstance(out, dict):
            out = next(iter(out.values()))

        arr = out.squeeze().detach().cpu().numpy().astype(np.float32)
        if arr.ndim == 3:
            if arr.shape[0] in (1, 3) and arr.shape[1] > 4 and arr.shape[2] > 4:
                arr = arr[0]
            else:
                arr = arr.max(axis=-1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        if arr.min() < 0.0 or arr.max() > 1.0:
            arr = 1.0 / (1.0 + np.exp(-np.clip(arr, -20.0, 20.0)))
        if arr.shape != (H, W):
            arr = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)
        return (np.clip(arr, 0.0, 1.0) >= self.edge_threshold).astype(np.uint8)

    def _run_single_method(
        self,
        method: str,
        pil_img: Image.Image,
        img_uint8: np.ndarray,
        device: torch.device,
        v1_model=None,
        hed_model=None,
        pidinet_model=None,
    ):
        """Run one iteration of the given method and return timing breakdown in seconds."""
        bb = self.evaluator.boundary_builder

        if method == "v1":
            if v1_model is None:
                v1_model = self._get_v1_model_for_device(device)
            self._sync(device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                conf_map = v1_model.patch_filter_all(pil_img)
            self._sync(device)
            t_patch = time.perf_counter() - t0

            t1 = time.perf_counter()
            mask = bb.build_v1_mask(conf_map)
            self._sync(device)
            t_post = time.perf_counter() - t1

            return mask, {
                "total_s": t_patch + t_post,
                "patch_s": t_patch,
                "post_s": t_post,
            }

        if method == "canny":
            self._sync(device)
            t0 = time.perf_counter()
            mask = bb.build_canny_mask(img_uint8)
            self._sync(device)
            elapsed = time.perf_counter() - t0
            return mask, {"total_s": elapsed, "patch_s": 0.0, "post_s": 0.0}

        if method in ("sobel", "laplacian"):
            self._sync(device)
            t0 = time.perf_counter()
            strength_map = self.evaluator._compute_edge_strength_map(
                method, pil_img, img_uint8, v1_model=v1_model
            )
            mask = (strength_map >= self.edge_threshold).astype(np.uint8)
            self._sync(device)
            elapsed = time.perf_counter() - t0
            return mask, {"total_s": elapsed, "patch_s": 0.0, "post_s": 0.0}

        if method == "hed":
            if hed_model is None:
                hed_model = self._get_hed_model_for_device(device)
            self._sync(device)
            t0 = time.perf_counter()
            mask = self._run_deep_edge_method(hed_model, img_uint8, device)
            self._sync(device)
            elapsed = time.perf_counter() - t0
            return mask, {"total_s": elapsed, "patch_s": elapsed, "post_s": 0.0}

        if method == "pidinet":
            if pidinet_model is None:
                pidinet_model = self._get_pidinet_model_for_device(device)
            self._sync(device)
            t0 = time.perf_counter()
            mask = self._run_deep_edge_method(pidinet_model, img_uint8, device)
            self._sync(device)
            elapsed = time.perf_counter() - t0
            return mask, {"total_s": elapsed, "patch_s": elapsed, "post_s": 0.0}

        raise ValueError(f"Unsupported method: {method}")

    @staticmethod
    def _summarize_durations(values):
        arr = np.asarray(values, dtype=np.float64)
        mean_s = float(arr.mean())
        return {
            "mean_s": mean_s,
            "median_s": float(np.median(arr)),
            "min_s": float(arr.min()),
            "max_s": float(arr.max()),
            "fps": float(1.0 / mean_s) if mean_s > 0.0 else 0.0,
        }

    def _collect_samples(self, max_images: int = 200):
        by_split_stem, by_stem = self.evaluator._build_image_index()
        if not by_stem:
            raise RuntimeError("No BSDS500 images found for speed benchmark.")

        samples = []
        for split_name in self.evaluator.splits:
            split_dir = (
                os.path.join(self.evaluator.mat_root, split_name)
                if self.evaluator.mat_root
                else None
            )
            if split_dir and os.path.isdir(split_dir):
                for fname in sorted(f for f in os.listdir(split_dir) if f.lower().endswith(".mat")):
                    stem = os.path.splitext(fname)[0]
                    img_path = self.evaluator._find_image_for_mat(
                        split_name, stem, by_split_stem, by_stem
                    )
                    if img_path and os.path.exists(img_path):
                        samples.append(img_path)
                        if max_images > 0 and len(samples) >= max_images:
                            return samples

        if not samples:
            limit = max_images if max_images > 0 else None
            samples = sorted(by_stem.values())[:limit]
        return samples

    def benchmark_dataset(self, max_images: int = 200, devices=("cpu", "cuda"), methods=None):
        """Benchmark per-method execution speed across BSDS500 samples on CPU and GPU."""
        samples = self._collect_samples(max_images=max_images)
        if methods:
            raw_list = [str(m).strip().lower() for m in methods]
            invalid = [m for m in raw_list if m not in self.SUPPORTED_METHODS]
            if invalid:
                raise ValueError(f"Unsupported methods: {invalid}")
            target_methods = raw_list
        else:
            target_methods = list(self.SUPPORTED_METHODS)

        report = {"num_images": len(samples), "devices": {}, "model_sizes": {}}

        for dev_mode in devices:
            try:
                device = self._resolve_device(dev_mode)
            except RuntimeError as e:
                report["devices"][str(dev_mode)] = {"available": False, "error": str(e)}
                continue

            v1_model = self._get_v1_model_for_device(device) if "v1" in target_methods else None
            hed_model = self._get_hed_model_for_device(device) if "hed" in target_methods else None
            pidinet_model = (
                self._get_pidinet_model_for_device(device)
                if "pidinet" in target_methods
                else None
            )

            per_method_totals = {m: [] for m in target_methods}
            per_method_patches = {m: [] for m in target_methods if m == "v1"}
            per_method_posts = {m: [] for m in target_methods if m == "v1"}

            warm_pil = self.evaluator._resize_width(Image.open(samples[0]).convert("RGB"))
            warm_u8 = np.array(warm_pil, dtype=np.uint8)
            for m in target_methods:
                for _ in range(self.warmup_runs):
                    self._run_single_method(
                        m,
                        warm_pil,
                        warm_u8,
                        device,
                        v1_model=v1_model,
                        hed_model=hed_model,
                        pidinet_model=pidinet_model,
                    )

            pbar = tqdm(samples, desc=f"Speed [{device.type.upper()}]", unit="img")
            for img_path in pbar:
                pil_img = self.evaluator._resize_width(Image.open(img_path).convert("RGB"))
                img_uint8 = np.array(pil_img, dtype=np.uint8)
                for m in target_methods:
                    img_rep_totals = []
                    img_rep_patches = []
                    img_rep_posts = []
                    for _ in range(self.repeats):
                        _, timing = self._run_single_method(
                            m,
                            pil_img,
                            img_uint8,
                            device,
                            v1_model=v1_model,
                            hed_model=hed_model,
                            pidinet_model=pidinet_model,
                        )
                        img_rep_totals.append(timing["total_s"])
                        if m == "v1":
                            img_rep_patches.append(timing["patch_s"])
                            img_rep_posts.append(timing["post_s"])
                    per_method_totals[m].append(float(np.mean(img_rep_totals)))
                    if m == "v1":
                        per_method_patches[m].append(float(np.mean(img_rep_patches)))
                        per_method_posts[m].append(float(np.mean(img_rep_posts)))
            pbar.close()

            dev_summary = {}
            for m in target_methods:
                item = {"total": self._summarize_durations(per_method_totals[m])}
                if m == "v1":
                    item["patch"] = self._summarize_durations(per_method_patches[m])
                    item["post"] = self._summarize_durations(per_method_posts[m])
                dev_summary[m] = item

            report["devices"][device.type] = {"available": True, "methods": dev_summary}

        report["model_sizes"] = {
            k: v
            for k, v in self._model_size_cache.items()
            if k in ("v1", "hed", "pidinet")
        }
        if report["model_sizes"]:
            self._print_model_size_summary(report["model_sizes"])

        return report
