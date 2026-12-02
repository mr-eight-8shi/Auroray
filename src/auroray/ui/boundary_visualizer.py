import argparse
import io
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
from PIL import Image

from ..core import BoundaryBuilder, V1Filter


HED_REPO_URL = "https://github.com/sniklaus/pytorch-hed.git"
HED_REPO_ZIP_URL = "https://github.com/sniklaus/pytorch-hed/archive/refs/heads/master.zip"
PIDINET_REPO_URL = "https://github.com/hellozhuo/pidinet.git"
PIDINET_REPO_ZIP_URL = "https://github.com/hellozhuo/pidinet/archive/refs/heads/master.zip"

DEFAULT_HED_WEIGHT_URL = (
    "http://content.sniklaus.com/github/pytorch-hed/network-bsds500.pytorch"
)
DEFAULT_PIDINET_WEIGHT_URL = (
    "https://huggingface.co/lllyasviel/Annotators/resolve/main/table5_pidinet.pth"
)


class BoundaryVisualizer:
    """Visualizes boundary extraction and region cutout comparing V1Filter, OpenCV, HED, and PiDiNet."""

    SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".pgm", ".ppm")

    def __init__(
        self,
        config,
        max_image_size=1028,
        contour_radius=0,
        fill_close_iter=2,
        fill_open_iter=0,
        fill_min_area=6,
        fill_dilate_iter=1,
        sobel_ksize=3,
        sobel_thresh_ratio=0.20,
        laplacian_ksize=3,
        laplacian_thresh=15,
        enable_hed_pidinet=False,
        deep_edge_thresh=0.50,
        auto_download_weights=True,
    ):
        self.config = config
        self.device = getattr(
            config, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"[BoundaryVisualizer] Using device: {self.device}")

        self.max_image_size = max_image_size
        self.contour_radius = contour_radius
        self.fill_close_iter = max(0, int(fill_close_iter))
        self.fill_open_iter = max(0, int(fill_open_iter))
        self.fill_min_area = max(0, int(fill_min_area))
        self.fill_dilate_iter = max(0, int(fill_dilate_iter))
        self.sobel_ksize = int(sobel_ksize) if int(sobel_ksize) % 2 == 1 else int(sobel_ksize) + 1
        self.sobel_thresh_ratio = float(sobel_thresh_ratio)
        self.laplacian_ksize = (
            int(laplacian_ksize) if int(laplacian_ksize) % 2 == 1 else int(laplacian_ksize) + 1
        )
        self.laplacian_thresh = int(laplacian_thresh)
        self.enable_hed_pidinet = bool(enable_hed_pidinet)
        self.deep_edge_thresh = float(deep_edge_thresh)
        self.auto_download_weights = bool(
            getattr(config, "auto_download_weights", auto_download_weights)
        )
        self.space_dir = getattr(config, "space_dir", "./")
        self.weights_dir = getattr(
            config, "weights_dir", os.path.join(self.space_dir, "weights")
        )
        self.external_dir = getattr(
            config, "external_dir", os.path.join(self.space_dir, "external")
        )

        self.boundary_builder = BoundaryBuilder()
        self._hed_model = None
        self._pidinet_model = None
        self._hed_load_failed = False
        self._pidinet_load_failed = False

    def _log_model_info(self, model):
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        buffer_elems = sum(b.numel() for b in model.buffers())

        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
        size_mb = (param_bytes + buffer_bytes) / (1024 ** 2)

        print(
            f"[Auroray Model Info]\n"
            f"  • Total Parameters    : {total_params:,}\n"
            f"  • Trainable Parameters: {trainable_params:,}\n"
            f"  • Buffer Elements     : {buffer_elems:,}\n"
            f"  • Estimated Size      : {size_mb:.3f} MB"
        )

    def _load_v1_model(self):
        print("Loading Auroray model onto device...")
        t_load_start = time.time()

        v1_model = V1Filter(self.config).load_pretrained()
        v1_model.eval()
        print(f"Auroray loaded in {time.time() - t_load_start:.2f}s")
        self._log_model_info(v1_model)
        return v1_model

    def _download_file_if_needed(self, url, dst_path, label=""):
        if dst_path and os.path.isfile(dst_path) and os.path.getsize(dst_path) > 0:
            return dst_path
        if not self.auto_download_weights or not url or not dst_path:
            return None

        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        tmp_path = dst_path + ".part"
        tag = f"[{label}] " if label else ""
        try:
            print(f"{tag}Downloading from {url} -> {dst_path}")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (BoundaryVisualizer)"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp_path, dst_path)
            print(f"{tag}Saved ({os.path.getsize(dst_path):,} bytes).")
            return dst_path
        except Exception as err:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            print(f"{tag}Download failed ({url}): {err}")
            return None

    def _ensure_repo(self, target_dir, git_url, zip_url, marker_rel_paths, label=""):
        for rel in marker_rel_paths:
            if os.path.exists(os.path.join(target_dir, rel)):
                return target_dir

        if not self.auto_download_weights:
            return None

        os.makedirs(os.path.dirname(os.path.abspath(target_dir)), exist_ok=True)
        tag = f"[{label}] " if label else ""

        if shutil.which("git"):
            try:
                print(f"{tag}Cloning {git_url} -> {target_dir}")
                subprocess.run(
                    ["git", "clone", "--depth", "1", git_url, target_dir],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                return target_dir
            except Exception as err:
                print(f"{tag}git clone failed: {err}")

        if zip_url:
            try:
                print(f"{tag}Downloading archive {zip_url} -> {target_dir}")
                req = urllib.request.Request(
                    zip_url,
                    headers={"User-Agent": "Mozilla/5.0 (BoundaryVisualizer)"},
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                extract_tmp = target_dir + "_extract"
                if os.path.exists(extract_tmp):
                    shutil.rmtree(extract_tmp, ignore_errors=True)
                with zipfile.ZipFile(io.BytesIO(data)) as zf:
                    zf.extractall(extract_tmp)
                entries = os.listdir(extract_tmp)
                src_root = (
                    os.path.join(extract_tmp, entries[0])
                    if len(entries) == 1 and os.path.isdir(os.path.join(extract_tmp, entries[0]))
                    else extract_tmp
                )
                if os.path.exists(target_dir):
                    shutil.rmtree(target_dir, ignore_errors=True)
                shutil.move(src_root, target_dir)
                shutil.rmtree(extract_tmp, ignore_errors=True)
                return target_dir
            except Exception as err:
                print(f"{tag}Zip download failed: {err}")

        return None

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

    def _load_hed_model(self):
        if self._hed_model is not None:
            return self._hed_model
        if self._hed_load_failed:
            return None

        for attr in ("hed_model", "hed"):
            m = getattr(self.config, attr, None)
            if m is not None and not callable(m):
                self._hed_model = m.to(self.device).eval() if hasattr(m, "to") else m
                return self._hed_model

        hed_dir = getattr(self.config, "hed_repo_dir", None) or os.path.join(
            self.external_dir, "pytorch-hed"
        )
        hed_dir = self._ensure_repo(
            target_dir=hed_dir,
            git_url=getattr(self.config, "hed_repo_url", HED_REPO_URL),
            zip_url=getattr(self.config, "hed_repo_zip_url", HED_REPO_ZIP_URL),
            marker_rel_paths=("run.py",),
            label="HED",
        )
        if not hed_dir:
            self._hed_load_failed = True
            return None

        self._add_sys_path(hed_dir)

        ckpt = getattr(self.config, "hed_weights", None) or getattr(self.config, "hed_ckpt", None)
        if not ckpt:
            for cand in (
                os.path.join(self.weights_dir, "network-bsds500.pytorch"),
                os.path.join(self.weights_dir, "hed_bsds500.pth"),
                os.path.join(hed_dir, "network-bsds500.pytorch"),
            ):
                if os.path.isfile(cand):
                    ckpt = cand
                    break

        if not ckpt:
            hed_url = getattr(self.config, "hed_weight_url", None) or DEFAULT_HED_WEIGHT_URL
            if hed_url:
                ckpt = self._download_file_if_needed(
                    url=hed_url,
                    dst_path=os.path.join(self.weights_dir, "network-bsds500.pytorch"),
                    label="HED",
                )

        if not ckpt or not os.path.isfile(ckpt):
            print(
                "[HED] Weight file (network-bsds500.pytorch) not found. "
                "Set config.hed_weights or config.hed_weight_url."
            )
            self._hed_load_failed = True
            return None

        try:
            import run as hed_run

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
                self._hed_model = net
                print(f"[HED] Loaded sniklaus/pytorch-hed with weights: {ckpt}")
                return self._hed_model
        except Exception as err:
            print(f"[HED] Failed to load model/weights [{ckpt}]: {err}")

        self._hed_load_failed = True
        return None

    def _build_pidinet_instance(self, pidinet_fn, pidinet_mod=None):
        arch_name = getattr(self.config, "pidinet_arch", None)
        if arch_name and pidinet_mod is not None and hasattr(pidinet_mod, arch_name):
            builder = getattr(pidinet_mod, arch_name)
            return builder()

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
        return pidinet_fn(ns)

    def _load_pidinet_model(self):
        if self._pidinet_model is not None:
            return self._pidinet_model
        if self._pidinet_load_failed:
            return None

        for attr in ("pidinet_model", "pidinet", "pidi_model"):
            m = getattr(self.config, attr, None)
            if m is not None and not callable(m):
                self._pidinet_model = m.to(self.device).eval() if hasattr(m, "to") else m
                return self._pidinet_model

        pidi_dir = getattr(self.config, "pidinet_repo_dir", None) or os.path.join(
            self.external_dir, "pidinet"
        )
        pidi_dir = self._ensure_repo(
            target_dir=pidi_dir,
            git_url=getattr(self.config, "pidinet_repo_url", PIDINET_REPO_URL),
            zip_url=getattr(self.config, "pidinet_repo_zip_url", PIDINET_REPO_ZIP_URL),
            marker_rel_paths=("models/pidinet.py", "models/__init__.py"),
            label="PiDiNet",
        )
        if not pidi_dir:
            self._pidinet_load_failed = True
            return None

        self._add_sys_path(pidi_dir)

        ckpt = getattr(self.config, "pidinet_weights", None) or getattr(
            self.config, "pidinet_ckpt", None
        )
        if not ckpt:
            for cand in (
                os.path.join(self.weights_dir, "table5_pidinet.pth"),
                os.path.join(pidi_dir, "trained_models", "table5_pidinet.pth"),
            ):
                if os.path.isfile(cand):
                    ckpt = cand
                    break

        if not ckpt:
            ckpt = self._download_file_if_needed(
                url=getattr(self.config, "pidinet_weight_url", DEFAULT_PIDINET_WEIGHT_URL),
                dst_path=os.path.join(self.weights_dir, "table5_pidinet.pth"),
                label="PiDiNet",
            )

        if not ckpt or not os.path.isfile(ckpt):
            print("[PiDiNet] Weight file (table5_pidinet.pth) not found.")
            self._pidinet_load_failed = True
            return None

        try:
            from models import pidinet as pidinet_fn
            try:
                from models import pidinet as _unused  # noqa: F401
                import importlib
                pidinet_mod = importlib.import_module("models.pidinet")
            except Exception:
                pidinet_mod = None

            net = self._build_pidinet_instance(pidinet_fn, pidinet_mod=pidinet_mod).to(self.device)
            raw = torch.load(ckpt, map_location=self.device)
            sd = self._extract_state_dict(raw)
            if sd is not None:
                try:
                    net.load_state_dict(sd, strict=True)
                except RuntimeError:
                    stripped = {
                        k.replace("module.", "").replace("net.", ""): v for k, v in sd.items()
                    }
                    net.load_state_dict(stripped, strict=False)
            net.eval()
            self._pidinet_model = net
            print(f"[PiDiNet] Loaded hellozhuo/pidinet with weights: {ckpt}")
            return self._pidinet_model
        except Exception as err:
            print(f"[PiDiNet] Failed to load model/weights [{ckpt}]: {err}")

        self._pidinet_load_failed = True
        return None

    def _predict_deep_edge_map(self, model, pil_img, img_uint8):
        """Run a real HED or PiDiNet model and return a normalized 2D float edge map [0, 1]."""
        H, W, _ = img_uint8.shape
        if model is None:
            return np.zeros((H, W), dtype=np.float32)

        x = torch.from_numpy(img_uint8).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        x = x.to(self.device)
        with torch.no_grad():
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
        return np.clip(arr, 0.0, 1.0)

    def _build_hed_mask(self, pil_img, img_uint8):
        edge_map = self._predict_deep_edge_map(self._load_hed_model(), pil_img, img_uint8)
        return (edge_map >= self.deep_edge_thresh).astype(np.uint8)

    def _build_pidinet_mask(self, pil_img, img_uint8):
        edge_map = self._predict_deep_edge_map(self._load_pidinet_model(), pil_img, img_uint8)
        return (edge_map >= self.deep_edge_thresh).astype(np.uint8)

    def _resize_if_needed(self, pil_img):
        w, h = pil_img.size
        target_width = 500
        if w > target_width:
            new_w = target_width
            new_h = int(h * (target_width / w))
            print(f"Resizing image from ({w}x{h}) to ({new_w}x{new_h}) [Width=500 fixed].")
            return pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return pil_img

    def _build_sobel_mask(self, img_uint8):
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize)
        mag = cv2.magnitude(gx, gy)
        max_val = float(mag.max()) if mag.size > 0 else 0.0
        if max_val <= 0.0:
            return np.zeros(gray.shape, dtype=np.uint8)
        thresh = max_val * self.sobel_thresh_ratio
        return (mag >= thresh).astype(np.uint8)

    def _build_laplacian_mask(self, img_uint8):
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=self.laplacian_ksize)
        abs_lap = cv2.convertScaleAbs(lap)
        return (abs_lap >= self.laplacian_thresh).astype(np.uint8)

    def _apply_display_opencv_correction(self, bin_mask):
        """Apply morphological cleanup for region cutout display."""
        mask = (np.asarray(bin_mask) > 0).astype(np.uint8)

        if self.fill_open_iter > 0:
            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel_open,
                iterations=self.fill_open_iter,
            )
            mask = (mask > 0).astype(np.uint8)

        if self.fill_close_iter > 0:
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel_close,
                iterations=self.fill_close_iter,
            )
            mask = (mask > 0).astype(np.uint8)

        if self.fill_min_area > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            cleaned = np.zeros_like(mask)
            for idx in range(1, num_labels):
                if stats[idx, cv2.CC_STAT_AREA] >= self.fill_min_area:
                    cleaned[labels == idx] = 1
            mask = cleaned

        if self.fill_dilate_iter > 0:
            kernel_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            mask = cv2.dilate(mask, kernel_dil, iterations=self.fill_dilate_iter)
            mask = (mask > 0).astype(np.uint8)

        return mask

    def _extract_filled_region_image(self, contour_mask, img_uint8, bg_color):
        H, W, _ = img_uint8.shape
        corrected_mask = self._apply_display_opencv_correction(contour_mask)

        kernel = np.ones((7, 7), np.uint8)
        mask_closed = cv2.morphologyEx(
            corrected_mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=max(1, int(self.fill_close_iter)),
        )
        mask_dilated = cv2.dilate(mask_closed, kernel, iterations=1)

        contours, _ = cv2.findContours(mask_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = (H * W) * 0.005
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

        filled_mask = np.zeros((H, W), dtype=np.uint8)
        if valid_contours:
            cv2.drawContours(filled_mask, valid_contours, -1, 255, thickness=cv2.FILLED)
        elif contours:
            cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)

        out_canvas = np.full((H, W, 3), bg_color, dtype=np.uint8)
        out_canvas[filled_mask == 255] = img_uint8[filled_mask == 255]
        return Image.fromarray(out_canvas)

    def _render_contour_canvas(self, edge_mask, img_uint8, bg_color):
        H, W, _ = img_uint8.shape
        canvas = np.full((H, W, 3), bg_color, dtype=np.uint8)
        binary_mask = np.zeros((H, W), dtype=np.uint8)

        edge_y, edge_x = np.where(edge_mask > 0)
        if len(edge_y) == 0:
            return canvas, binary_mask

        r_pad = max(0, int(self.contour_radius))
        if r_pad == 0:
            canvas[edge_y, edge_x] = img_uint8[edge_y, edge_x]
            binary_mask[edge_y, edge_x] = 255
        else:
            for idx in range(len(edge_y)):
                px = int(edge_x[idx])
                py = int(edge_y[idx])

                y1 = max(0, py - r_pad)
                y2 = min(H, py + r_pad + 1)
                x1 = max(0, px - r_pad)
                x2 = min(W, px + r_pad + 1)

                patch_region = img_uint8[y1:y2, x1:x2]
                if patch_region.size > 0:
                    r_c, g_c, b_c = patch_region.mean(axis=(0, 1))
                else:
                    r_c, g_c, b_c = img_uint8[py, px]

                canvas[y1:y2, x1:x2] = [r_c, g_c, b_c]
                binary_mask[y1:y2, x1:x2] = 255

        return canvas, binary_mask

    def resolve_target_dataset_dir(self, dataset_dir=None):
        """Resolve target image directory from dataset_dir (name, relative path under dataset_dir, or direct path)."""
        base_root = getattr(self.config, "dataset_dir", "dataset")
        if dataset_dir is None or not str(dataset_dir).strip():
            return base_root

        raw = str(dataset_dir).strip().strip('"').strip("'")
        if raw.lower() in ("all", "dataset", "."):
            return base_root

        candidates = []
        if os.path.isabs(raw):
            candidates.append(raw)
        else:
            candidates.append(os.path.join(base_root, raw))
            candidates.append(raw)

        for cand in candidates:
            if os.path.exists(cand):
                return os.path.abspath(cand)

        return os.path.abspath(candidates[0])

    def _build_dataset_output_subdir(self, dataset_dir=None):
        """Build a clean subdirectory name from dataset_dir so different datasets don't mix."""
        if dataset_dir is None or not str(dataset_dir).strip():
            return ""

        raw = str(dataset_dir).strip().strip('"').strip("/")
        if raw.lower() in ("all", "dataset", "."):
            return ""

        parts = [
            p.strip()
            for p in raw.replace("\\", "/").split("/")
            if p.strip() and p.strip() != "."
        ]
        if not parts:
            return ""

        safe_parts = [
            "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in part).strip("_")
            for part in parts
        ]
        safe_parts = [p for p in safe_parts if p]
        return "_".join(safe_parts)

    def _resolve_output_dir(self, mode_name, dataset_dir=None):
        """Build output path <space_dir>/boundary_filtered_results/<mode_name>[/<dataset_subdir>]."""
        output_root = os.path.join(self.space_dir, "boundary_filtered_results", mode_name)
        sub_dir = self._build_dataset_output_subdir(dataset_dir)
        if sub_dir:
            output_root = os.path.join(output_root, sub_dir)
        os.makedirs(output_root, exist_ok=True)
        return output_root

    @staticmethod
    def _is_allowed_image_path(full_path):
        """Filter allowed dataset paths (excludes BSDS500_mat, non-target BIPED paths, and NYU depth maps)."""
        parts = [p.lower() for p in os.path.normpath(full_path).split(os.sep) if p]

        if "bsds500_mat" in parts:
            return False

        if "biped" in parts:
            idx = parts.index("biped")
            sub = parts[idx + 1 :]
            allowed_test = ["edges", "imgs", "test", "rgbr"]
            allowed_train = ["edges", "imgs", "train", "rgbr", "real"]
            return (
                len(sub) >= len(allowed_test) and sub[: len(allowed_test)] == allowed_test
            ) or (
                len(sub) >= len(allowed_train) and sub[: len(allowed_train)] == allowed_train
            )

        if "nyu-depth" in parts:
            idx = parts.index("nyu-depth")
            sub = parts[idx + 1 :]
            if not sub or sub[0] != "images":
                return False
            return len(sub) >= 2 and sub[1] in ("train", "val")

        return True

    def _collect_image_files(self, root_dir):
        collected = []
        for current_root, _, files in os.walk(root_dir):
            for fname in sorted(files):
                if fname.lower().endswith(self.SUPPORTED_EXTS):
                    full_path = os.path.join(current_root, fname)
                    if not self._is_allowed_image_path(full_path):
                        continue
                    rel_path = os.path.relpath(full_path, root_dir)
                    collected.append((full_path, rel_path))
        return collected

    def _filter_image_items(self, image_items, target_files):
        """Filter collected (full_path, rel_path) items by file name, relative path, or stem."""
        if not target_files:
            return image_items

        normalized_targets = []
        for raw_t in target_files:
            t = raw_t.strip().strip('"').strip("'")
            if not t:
                continue
            normalized_targets.append(t.replace("\\", "/").lower())

        if not normalized_targets:
            return image_items

        matched = []
        matched_target_keys = set()

        for full_path, rel_path in image_items:
            rel_norm = rel_path.replace("\\", "/").lower()
            base_norm = os.path.basename(rel_norm)
            stem_norm = os.path.splitext(base_norm)[0]

            hit = False
            for t in normalized_targets:
                t_stem = os.path.splitext(t)[0]
                if (
                    t == rel_norm
                    or t == base_norm
                    or t == stem_norm
                    or (t == t_stem and stem_norm == t_stem)
                ):
                    hit = True
                    matched_target_keys.add(t)
                    break

            if hit:
                matched.append((full_path, rel_path))

        missing = [t for t in normalized_targets if t not in matched_target_keys]
        if missing:
            print(f"[Warning] Target image(s) not found in dataset: {', '.join(missing)}")

        return matched

    def _save_all_edges_grid_png(self, chunk_records, out_path, include_hed_pidinet=False):
        """Save a 10-column comparison grid PNG with optional HED and PiDiNet rows at the bottom."""
        num_cols = 10
        row_labels = [
            "Original",
            "Auroray",
            "Canny",
            "Sobel",
            "Laplacian",
        ]
        row_keys = [
            "original",
            "v1",
            "canny",
            "sobel",
            "laplacian",
        ]
        if include_hed_pidinet:
            row_labels.extend(["HED", "PiDiNet"])
            row_keys.extend(["hed", "pidinet"])

        num_rows = len(row_labels)
        fig_h = 13.5 if include_hed_pidinet else 10.5
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, fig_h))

        try:
            for r in range(num_rows):
                key = row_keys[r]
                for c in range(num_cols):
                    ax = axes[r, c]
                    ax.axis("off")

                    if c >= len(chunk_records):
                        continue

                    rec = chunk_records[c]
                    ax.imshow(rec[key])
                    if r == 0:
                        ax.set_title(rec["title"], fontsize=8, fontweight="bold")

                    if c == 0:
                        ax.text(
                            -0.08,
                            0.5,
                            row_labels[r],
                            transform=ax.transAxes,
                            fontsize=9,
                            fontweight="bold",
                            va="center",
                            ha="right",
                            rotation=90,
                        )

            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            fig.subplots_adjust(wspace=0.05, hspace=0.12)
            fig.savefig(out_path, dpi=120, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        finally:
            plt.close(fig)

    def visualize_all_edges(self, target_files=None, dataset_dir=None, enable_hed_pidinet=None):
        """Save 10-image comparison grid PNGs for edge methods (optionally appending HED & PiDiNet)."""
        use_deep = (
            self.enable_hed_pidinet if enable_hed_pidinet is None else bool(enable_hed_pidinet)
        )

        target_root = self.resolve_target_dataset_dir(dataset_dir)
        if not target_root or not os.path.exists(target_root):
            print(f"dataset_dir not found: [{target_root}]")
            return

        all_items = self._collect_image_files(target_root)
        if not all_items:
            print(f"No image files found under: [{target_root}]")
            return

        image_items = self._filter_image_items(all_items, target_files)
        if not image_items:
            print("No matching target images to visualize.")
            return

        try:
            v1_model = self._load_v1_model()
        except Exception as data_err:
            print(data_err)
            return

        if use_deep:
            hed_loaded = self._load_hed_model() is not None
            pidi_loaded = self._load_pidinet_model() is not None
            if not hed_loaded or not pidi_loaded:
                print(
                    f"[Warning] HED/PiDiNet requested, but models available -> "
                    f"HED={hed_loaded}, PiDiNet={pidi_loaded} (missing models render blank)."
                )

        output_root = self._resolve_output_dir("all_edges", dataset_dir=dataset_dir)
        bg_color = np.array([255, 245, 235], dtype=np.uint8)

        print(
            f"\n--- Edge Grid Visualization Started "
            f"(HED+PiDiNet={'ON' if use_deep else 'OFF'}, "
            f"Source={target_root}, Output={output_root}, Target={len(image_items)}/{len(all_items)}) ---"
        )

        grid_records = []
        seen_grid_keys = set()
        grid_index = 1

        for img_path, rel_path in image_items:
            print(f"\nProcessing image: [{rel_path}]")
            try:
                raw_pil_img = Image.open(img_path).convert("RGB")
            except Exception as load_err:
                print(f"  Failed to open [{rel_path}]: {load_err}")
                continue

            pil_img = self._resize_if_needed(raw_pil_img)
            img_uint8 = np.array(pil_img, dtype=np.uint8)

            is_biped = (
                "biped" in str(target_root).lower()
                or "biped" in str(rel_path).lower()
            )
            orig_vis = (255 - img_uint8) if is_biped else img_uint8

            conf_map = v1_model.patch_filter_all(pil_img)
            v1_bin = self.boundary_builder.build_v1_mask(conf_map)
            v1_canvas, _ = self._render_contour_canvas(
                self.boundary_builder.build_thick_mask(v1_bin), img_uint8, bg_color
            )

            canny_bin = self.boundary_builder.build_canny_mask(img_uint8)
            canny_canvas, _ = self._render_contour_canvas(
                self.boundary_builder.build_thick_mask(canny_bin), img_uint8, bg_color
            )

            sobel_bin = self._build_sobel_mask(img_uint8)
            sobel_canvas, _ = self._render_contour_canvas(
                self.boundary_builder.build_thick_mask(sobel_bin), img_uint8, bg_color
            )

            lap_bin = self._build_laplacian_mask(img_uint8)
            lap_canvas, _ = self._render_contour_canvas(
                self.boundary_builder.build_thick_mask(lap_bin), img_uint8, bg_color
            )

            rec = {
                "title": os.path.basename(rel_path),
                "original": orig_vis,
                "v1": v1_canvas,
                "canny": canny_canvas,
                "sobel": sobel_canvas,
                "laplacian": lap_canvas,
            }

            if use_deep:
                hed_bin = self._build_hed_mask(pil_img, img_uint8)
                hed_canvas, _ = self._render_contour_canvas(
                    self.boundary_builder.build_thick_mask(hed_bin), img_uint8, bg_color
                )
                pidi_bin = self._build_pidinet_mask(pil_img, img_uint8)
                pidi_canvas, _ = self._render_contour_canvas(
                    self.boundary_builder.build_thick_mask(pidi_bin), img_uint8, bg_color
                )
                rec["hed"] = hed_canvas
                rec["pidinet"] = pidi_canvas

            rel_dir = os.path.dirname(rel_path)
            rel_stem = os.path.splitext(os.path.basename(rel_path))[0]
            grid_key = os.path.join(rel_dir, rel_stem).lower()
            if grid_key not in seen_grid_keys:
                seen_grid_keys.add(grid_key)
                grid_records.append(rec)

                if len(grid_records) == 10:
                    grid_path = os.path.join(output_root, f"all_edges_grid_{grid_index:03d}.png")
                    self._save_all_edges_grid_png(
                        grid_records, grid_path, include_hed_pidinet=use_deep
                    )
                    print(f"  Saved all-edges grid #{grid_index:03d} ({len(grid_records)} images).")
                    grid_records = []
                    grid_index += 1

        if grid_records:
            grid_path = os.path.join(output_root, f"all_edges_grid_{grid_index:03d}.png")
            self._save_all_edges_grid_png(
                grid_records, grid_path, include_hed_pidinet=use_deep
            )
            print(f"  Saved all-edges grid #{grid_index:03d} ({len(grid_records)} images).")

        print("\nAll vertical edge comparison grids saved successfully!\n")

    def _save_summary_grid_png(self, chunk_records, out_path):
        num_cols = 10
        num_rows = 5
        row_labels = [
            "Original",
            "Auroray",
            "OpenCV",
            "Auroray Filled",
            "OpenCV Filled",
        ]

        fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, 10.5))

        try:
            for r in range(num_rows):
                for c in range(num_cols):
                    ax = axes[r, c]
                    ax.axis("off")

                    if c >= len(chunk_records):
                        continue

                    rec = chunk_records[c]
                    if r == 0:
                        ax.imshow(rec["original"])
                        ax.set_title(rec["title"], fontsize=8, fontweight="bold")
                    elif r == 1:
                        ax.imshow(rec["v1_contour"])
                    elif r == 2:
                        ax.imshow(rec["opencv_contour"])
                    elif r == 3:
                        ax.imshow(rec["v1_filled"])
                    elif r == 4:
                        ax.imshow(rec["opencv_filled"])

                    if c == 0:
                        ax.text(
                            -0.08,
                            0.5,
                            row_labels[r],
                            transform=ax.transAxes,
                            fontsize=9,
                            fontweight="bold",
                            va="center",
                            ha="right",
                            rotation=90,
                        )

            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            fig.subplots_adjust(wspace=0.05, hspace=0.12)
            fig.savefig(out_path, dpi=120, bbox_inches="tight", pad_inches=0.05, facecolor="white")
        finally:
            plt.close(fig)

    def visualize_sample_images(self, target_files=None, dataset_dir=None):
        target_root = self.resolve_target_dataset_dir(dataset_dir)
        if not target_root or not os.path.exists(target_root):
            print(f"dataset_dir not found: [{target_root}]")
            return

        all_items = self._collect_image_files(target_root)
        if not all_items:
            print(f"No image files found under: [{target_root}]")
            return

        image_items = self._filter_image_items(all_items, target_files)
        if not image_items:
            print("No matching target images to visualize.")
            return

        try:
            v1_model = self._load_v1_model()
        except Exception as data_err:
            print(data_err)
            return

        output_root = self._resolve_output_dir("summary", dataset_dir=dataset_dir)
        bg_color = np.array([255, 245, 235], dtype=np.uint8)

        print(
            f"\n--- V1 & OpenCV Boundary Visualization Started "
            f"(Source={target_root}, Output={output_root}, Target={len(image_items)}/{len(all_items)}, "
            f"Dynamic={self.boundary_builder.use_dynamic_thresh}, Thresh={self.boundary_builder.edge_thresh}, "
            f"MinArea={self.boundary_builder.min_area}) ---"
        )

        summary_records = []
        seen_summary_keys = set()
        grid_index = 1

        for img_path, rel_path in image_items:
            print(f"\nProcessing image: [{rel_path}]")
            t_img_start = time.time()

            try:
                raw_pil_img = Image.open(img_path).convert("RGB")
            except Exception as load_err:
                print(f"  Failed to open [{rel_path}]: {load_err}")
                continue

            pil_img = self._resize_if_needed(raw_pil_img)
            img_uint8 = np.array(pil_img, dtype=np.uint8)
            H, W, _ = img_uint8.shape

            t_v1_start = time.time()
            conf_map = v1_model.patch_filter_all(pil_img)
            v1_bin = self.boundary_builder.build_v1_mask(conf_map)
            v1_vis_mask = self.boundary_builder.build_thick_mask(v1_bin)
            canvas_v1_contour, _ = self._render_contour_canvas(
                v1_vis_mask, img_uint8, bg_color
            )
            v1_contour_pil = Image.fromarray(canvas_v1_contour)
            v1_filled_pil = self._extract_filled_region_image(
                v1_bin, img_uint8, bg_color
            )
            t_v1_elapsed = time.time() - t_v1_start

            t_opencv_start = time.time()
            canny_bin = self.boundary_builder.build_canny_mask(img_uint8)
            canny_vis_mask = self.boundary_builder.build_thick_mask(canny_bin)
            canvas_opencv_contour = np.full((H, W, 3), bg_color, dtype=np.uint8)
            canvas_opencv_contour[canny_vis_mask > 0] = img_uint8[canny_vis_mask > 0]
            opencv_contour_pil = Image.fromarray(canvas_opencv_contour)
            opencv_filled_pil = self._extract_filled_region_image(
                canny_bin, img_uint8, bg_color
            )
            t_opencv_elapsed = time.time() - t_opencv_start

            print(
                f"  Times -> Auroray: {t_v1_elapsed:.3f}s | "
                f"OpenCV: {t_opencv_elapsed:.3f}s"
            )

            rel_dir = os.path.dirname(rel_path)
            rel_stem = os.path.splitext(os.path.basename(rel_path))[0]
            summary_key = os.path.join(rel_dir, rel_stem).lower()
            if summary_key not in seen_summary_keys:
                seen_summary_keys.add(summary_key)
                summary_records.append({
                    "title": os.path.basename(rel_path),
                    "original": pil_img,
                    "v1_contour": v1_contour_pil,
                    "opencv_contour": opencv_contour_pil,
                    "v1_filled": v1_filled_pil,
                    "opencv_filled": opencv_filled_pil,
                })

                if len(summary_records) == 10:
                    grid_path = os.path.join(output_root, f"summary_grid_{grid_index:03d}.png")
                    self._save_summary_grid_png(summary_records, grid_path)
                    print(f"  Saved summary grid #{grid_index:03d} ({len(summary_records)} images).")
                    summary_records = []
                    grid_index += 1

            print(f"  Finished [{rel_path}] in {time.time() - t_img_start:.2f}s.")

        if summary_records:
            grid_path = os.path.join(output_root, f"summary_grid_{grid_index:03d}.png")
            self._save_summary_grid_png(summary_records, grid_path)
            print(f"  Saved summary grid #{grid_index:03d} ({len(summary_records)} images).")

        print("\nAll summary grids saved successfully!\n")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Visualize boundary extraction across edge detectors."
    )
    parser.add_argument("--dataset-dir", default=None, help="Target dataset directory")
    parser.add_argument("--targets", nargs="*", default=None, help="Target image names or paths")
    hed_group = parser.add_mutually_exclusive_group()
    hed_group.add_argument(
        "--enable-hed-pidinet",
        "--hed-pidinet",
        dest="enable_hed_pidinet",
        action="store_true",
        default=False,
        help="Run and append HED and PiDiNet rows at the bottom of the edge grid",
    )
    hed_group.add_argument(
        "--disable-hed-pidinet",
        "--no-hed-pidinet",
        dest="enable_hed_pidinet",
        action="store_false",
        help="Skip running HED and PiDiNet rows",
    )
    return parser.parse_args(argv)
