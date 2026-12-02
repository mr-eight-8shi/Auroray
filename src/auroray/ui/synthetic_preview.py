import math
import os
import numpy as np
import torch
from matplotlib.patches import Rectangle

from ..core import BackgroundDataHelper
from ..core import ObjectDataHelper
from ..core import V1TrainingDataGenerator


class SyntheticOverviewGenerator:
    """Render 8-row synthetic pipeline overview PNGs across 10-sample columns."""

    MIN_STD_DIAMETER = 3.0
    MAX_STD_DIAMETER = 64.0
    MIN_REP_DIAMETER = 20.0
    MAX_REP_DIAMETER = 64.0
    CENTER_WIN_SIZE = 10
    PATTERN_SCHEDULE_10 = (True, False, True, True, False, True, True, False, True, True)

    def __init__(
        self,
        config,
        patch_size=16,
        scene_size=80,
        stride=10,
        n_cols_per_png=10,
        n_pngs=2,
        seed=42,
        log_func=print,
    ):
        self.config = config
        self.patch_size = int(patch_size)
        self.scene_size = max(self.patch_size + 8, int(scene_size))
        self.stride = int(stride)
        self.n_cols_per_png = max(1, int(n_cols_per_png))
        self.n_pngs = max(1, int(n_pngs))
        self.n_total = self.n_cols_per_png * self.n_pngs
        self.seed = int(seed)
        self.log_func = log_func

        self.cache_dir = os.path.join(self.config.space_dir, "cache", "v1_filter")
        self.preview_dir = os.path.join(self.config.space_dir, "models")
        os.makedirs(self.preview_dir, exist_ok=True)

        self.bg_helper = BackgroundDataHelper(
            patch_size=self.patch_size,
            cache_dir=self.cache_dir,
            preview_dir=self.preview_dir,
            device=self.config.device,
        )
        self.obj_helper = ObjectDataHelper(
            patch_size=self.patch_size,
            stride=self.stride,
            cache_dir=self.cache_dir,
            preview_dir=self.preview_dir,
            device=self.config.device,
        )
        self.generator = V1TrainingDataGenerator(
            patch_size=self.patch_size,
            stride=self.stride,
            cache_dir=self.cache_dir,
            preview_dir=self.preview_dir,
            obj_helper=self.obj_helper,
            bg_helper=self.bg_helper,
            device=self.config.device,
        )

    def _center_10x10_slice(self):
        """Return the centered window slice (start, end) within patch_size."""
        ps = self.patch_size
        win = min(ps, self.CENTER_WIN_SIZE)
        start = (ps - win) // 2
        end = start + win
        return start, end

    def _has_center_10x10_shell(self, shell_16x16: np.ndarray) -> bool:
        s, e = self._center_10x10_slice()
        return bool(np.any(shell_16x16[s:e, s:e] > 0.5))

    def _get_single_background_rgb(self):
        ps = self.patch_size
        bg_pool = self.generator.bg_pool
        if bg_pool is not None and len(bg_pool) > 0:
            pool_arr = np.asarray(bg_pool, dtype=np.float32)
            if pool_arr.ndim == 4 and pool_arr.shape[-1] == 3:
                idx = int(np.random.randint(0, len(pool_arr)))
                return np.clip(pool_arr[idx], 0.0, 1.0)

        for method_name in ("generate_background_batch", "sample_backgrounds", "get_background_batch"):
            fn = getattr(self.bg_helper, method_name, None)
            if callable(fn):
                arr = np.asarray(fn(1), dtype=np.float32)
                if arr.ndim == 4 and arr.shape[-1] == 3 and len(arr) > 0:
                    return np.clip(arr[0], 0.0, 1.0)

        return np.random.uniform(0.2, 0.8, size=(ps, ps, 3)).astype(np.float32)

    def _expand_background_to_scene(self, bg_16x16: np.ndarray) -> np.ndarray:
        """Tile a patch-sized background into a scene_size x scene_size canvas."""
        ss = self.scene_size
        ps = self.patch_size
        reps_y = (ss + ps - 1) // ps
        reps_x = (ss + ps - 1) // ps
        tiled = np.tile(bg_16x16, (reps_y, reps_x, 1))[:ss, :ss]
        return np.clip(tiled, 0.0, 1.0).astype(np.float32)

    @classmethod
    def _make_object_sprite(cls, diameter: float, kind: str, canvas_size: int = 32) -> np.ndarray:
        """Generate a standalone RGBA object sprite for display and compositing."""
        h = w = int(canvas_size)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = (h - 1) * 0.5, (w - 1) * 0.5

        max_diam = max(cls.MAX_STD_DIAMETER, cls.MAX_REP_DIAMETER)
        norm_r = np.clip((float(diameter) / max_diam) * (h * 0.44), 2.0, h * 0.46)

        mode = int(np.random.randint(0, 6))
        if kind == "focus":
            mode = int(np.random.choice([0, 1, 2, 3, 4]))

        angle = float(np.random.uniform(0.0, np.pi))
        ca, sa = math.cos(angle), math.sin(angle)
        dx = xx - cx
        dy = yy - cy
        rx = ca * dx + sa * dy
        ry = -sa * dx + ca * dy

        if mode == 0:
            mask = np.sqrt(rx * rx + ry * ry) <= norm_r
        elif mode == 1:
            mask = ((rx / (norm_r * 1.15)) ** 2 + (ry / (norm_r * 0.75)) ** 2) <= 1.0
        elif mode == 2:
            mask = (np.abs(rx) <= norm_r * 0.95) & (np.abs(ry) <= norm_r * 0.72)
        elif mode == 3:
            tri_h = norm_r * 1.7
            y_norm = (ry + tri_h * 0.5) / max(tri_h, 1e-5)
            half_w = np.clip(y_norm, 0.0, 1.0) * (norm_r * 1.05)
            mask = (y_norm >= 0.0) & (y_norm <= 1.0) & (np.abs(rx) <= half_w)
        elif mode == 4:
            mask = (np.abs(rx) + np.abs(ry)) <= norm_r * 1.15
        else:
            theta = np.arctan2(ry, rx)
            rad = np.sqrt(rx * rx + ry * ry)
            mod_r = norm_r * (0.85 + 0.18 * np.cos(3.0 * theta + angle) + 0.10 * np.sin(5.0 * theta))
            mask = rad <= mod_r

        base_col = np.random.uniform(0.25, 0.95, size=(3,)).astype(np.float32)
        sub_col = np.clip(base_col + np.random.uniform(-0.35, 0.35, size=(3,)), 0.05, 0.98).astype(np.float32)

        tex_type = int(np.random.randint(0, 3))
        if tex_type == 0:
            pattern = 0.5 + 0.5 * np.sin((rx * 0.45 + ry * 0.35))
        elif tex_type == 1:
            pattern = ((np.floor(rx / 3.0) + np.floor(ry / 3.0)).astype(np.float32) % 2.0)
        else:
            pattern = np.clip(0.5 + 0.5 * (rx / max(norm_r, 1.0)), 0.0, 1.0)

        rgb = (
            base_col[None, None, :] * (1.0 - 0.35 * pattern[..., None])
            + sub_col[None, None, :] * (0.35 * pattern[..., None])
        )
        shade = np.clip(0.85 + 0.20 * ((-rx - ry) / max(norm_r * 1.4, 1.0)), 0.65, 1.15)
        rgb = np.clip(rgb * shade[..., None], 0.0, 1.0)

        alpha = mask.astype(np.float32)
        return np.dstack([rgb, alpha])

    @staticmethod
    def _extract_shell_mask(alpha_2d: np.ndarray) -> np.ndarray:
        """Extract the outer shell mask from a 2D object alpha mask."""
        h, w = alpha_2d.shape
        fg_bin = (alpha_2d > 0.5).astype(np.float32)
        if h < 3 or w < 3:
            return fg_bin
        padded = np.pad(fg_bin, 1, mode="constant", constant_values=0.0)
        eroded = (
            padded[0:h, 1 : w + 1]
            - padded[2 : h + 2, 1 : w + 1]
            - padded[1 : h + 1, 0:w]
            - padded[1 : h + 1, 2 : w + 2]
        )
        return np.clip(fg_bin - eroded, 0.0, 1.0)

    def _compose_scene_and_crop_16x16(
        self,
        bg_16x16: np.ndarray,
        std_objs: list,
        rep_obj: dict | None,
        want_positive: bool,
        neg_variant: int = 0,
    ):
        """Composite objects onto the scene and extract a patch_size crop and representative shell."""
        ss = self.scene_size
        ps = self.patch_size
        c_start, c_end = self._center_10x10_slice()

        canvas = self._expand_background_to_scene(bg_16x16)
        rep_shell_scene = np.zeros((ss, ss), dtype=np.float32)
        rep_fg_scene = np.zeros((ss, ss), dtype=np.float32)
        placed_centers = []
        focus_center = None

        for obj in std_objs:
            rgba = obj["rgba"]
            diam = float(obj["diameter"])
            th = max(2, min(ss - 2, int(round(diam))))
            tw = max(2, min(ss - 2, int(round(diam))))

            sh, sw, _ = rgba.shape
            yi = np.clip(np.floor(np.linspace(0, sh - 1, th)).astype(int), 0, sh - 1)
            xi = np.clip(np.floor(np.linspace(0, sw - 1, tw)).astype(int), 0, sw - 1)
            sub_rgba = rgba[np.ix_(yi, xi)]

            top = int(np.random.randint(0, max(1, ss - th + 1)))
            left = int(np.random.randint(0, max(1, ss - tw + 1)))
            a = sub_rgba[..., 3:4]
            canvas[top : top + th, left : left + tw] = (
                canvas[top : top + th, left : left + tw] * (1.0 - a) + sub_rgba[..., :3] * a
            )
            placed_centers.append((left + tw * 0.5, top + th * 0.5))

        if rep_obj is not None:
            rgba = rep_obj["rgba"]
            diam = max(self.MIN_REP_DIAMETER, float(rep_obj["diameter"]))
            th = max(int(round(self.MIN_REP_DIAMETER)), min(ss - 2, int(round(diam))))
            tw = max(int(round(self.MIN_REP_DIAMETER)), min(ss - 2, int(round(diam))))

            sh, sw, _ = rgba.shape
            yi = np.clip(np.floor(np.linspace(0, sh - 1, th)).astype(int), 0, sh - 1)
            xi = np.clip(np.floor(np.linspace(0, sw - 1, tw)).astype(int), 0, sw - 1)
            sub_rgba = rgba[np.ix_(yi, xi)]

            if want_positive and placed_centers:
                anchor_x, anchor_y = placed_centers[0]
                left = int(np.clip(round(anchor_x - tw * 0.5 + np.random.randint(-8, 9)), 0, max(0, ss - tw)))
                top = int(np.clip(round(anchor_y - th * 0.5 + np.random.randint(-8, 9)), 0, max(0, ss - th)))
            else:
                top = int(np.random.randint(0, max(1, ss - th + 1)))
                left = int(np.random.randint(0, max(1, ss - tw + 1)))

            a = sub_rgba[..., 3:4]
            canvas[top : top + th, left : left + tw] = (
                canvas[top : top + th, left : left + tw] * (1.0 - a) + sub_rgba[..., :3] * a
            )

            fg_part = (sub_rgba[..., 3] > 0.5).astype(np.float32)
            shell = self._extract_shell_mask(sub_rgba[..., 3])
            rep_fg_scene[top : top + th, left : left + tw] = np.maximum(
                rep_fg_scene[top : top + th, left : left + tw], fg_part
            )
            rep_shell_scene[top : top + th, left : left + tw] = np.maximum(
                rep_shell_scene[top : top + th, left : left + tw], shell
            )

            shell_ys, shell_xs = np.where(rep_shell_scene > 0.5)
            if len(shell_ys) > 0:
                focus_center = (float(np.mean(shell_xs)), float(np.mean(shell_ys)))

        noise = np.random.normal(0.0, 0.012, size=canvas.shape).astype(np.float32)
        overlay_scene = np.clip(canvas + noise, 0.0, 1.0)

        max_start = max(0, ss - ps)
        if want_positive and focus_center is not None:
            cx, cy = focus_center
            best_top = int(np.clip(round(cy - ps * 0.5), 0, max_start))
            best_left = int(np.clip(round(cx - ps * 0.5), 0, max_start))
            best_score = -1.0

            for _ in range(60):
                cand_top = int(
                    np.clip(round(cy + np.random.randint(-12, 13) - ps * 0.5), 0, max_start)
                )
                cand_left = int(
                    np.clip(round(cx + np.random.randint(-12, 13) - ps * 0.5), 0, max_start)
                )
                sub_shell = rep_shell_scene[cand_top : cand_top + ps, cand_left : cand_left + ps]
                center_shell_cnt = float(np.sum(sub_shell[c_start:c_end, c_start:c_end] > 0.5))
                if center_shell_cnt <= 0.0:
                    continue

                outside_mask = np.ones((ss, ss), dtype=bool)
                outside_mask[cand_top : cand_top + ps, cand_left : cand_left + ps] = False
                has_outside = bool(np.any(rep_fg_scene[outside_mask] > 0.5))

                score = center_shell_cnt * 10.0 + float(np.sum(sub_shell > 0.5)) + (25.0 if has_outside else -10.0)
                if score > best_score:
                    best_score = score
                    best_top, best_left = cand_top, cand_left

            top, left = best_top, best_left
        else:
            top = int(np.random.randint(0, max_start + 1))
            left = int(np.random.randint(0, max_start + 1))

            if neg_variant == 1 and focus_center is not None:
                cx, cy = focus_center
                for _ in range(50):
                    cand_top = int(np.clip(round(cy - ps * 0.5 + np.random.randint(-3, 4)), 0, max_start))
                    cand_left = int(np.clip(round(cx - ps * 0.5 + np.random.randint(-3, 4)), 0, max_start))
                    sub_shell = rep_shell_scene[cand_top : cand_top + ps, cand_left : cand_left + ps]
                    sub_fg = rep_fg_scene[cand_top : cand_top + ps, cand_left : cand_left + ps]
                    if float(np.sum(sub_shell > 0.5)) == 0.0 and float(np.sum(sub_fg > 0.5)) > 0.0:
                        top, left = cand_top, cand_left
                        break
            elif neg_variant == 2 and focus_center is not None:
                cx, cy = focus_center
                for _ in range(60):
                    cand_top = int(np.clip(round(cy - ps * 0.5 + np.random.randint(-14, 15)), 0, max_start))
                    cand_left = int(np.clip(round(cx - ps * 0.5 + np.random.randint(-14, 15)), 0, max_start))
                    sub_shell = rep_shell_scene[cand_top : cand_top + ps, cand_left : cand_left + ps]
                    has_any_shell = float(np.sum(sub_shell > 0.5)) > 0.0
                    has_center_shell = float(np.sum(sub_shell[c_start:c_end, c_start:c_end] > 0.5)) > 0.0
                    if has_any_shell and not has_center_shell:
                        top, left = cand_top, cand_left
                        break
            else:
                for _ in range(50):
                    cand_top = int(np.random.randint(0, max_start + 1))
                    cand_left = int(np.random.randint(0, max_start + 1))
                    if float(np.sum(rep_shell_scene[cand_top : cand_top + ps, cand_left : cand_left + ps] > 0.5)) == 0.0:
                        top, left = cand_top, cand_left
                        break

        crop_16x16 = np.clip(overlay_scene[top : top + ps, left : left + ps].copy(), 0.0, 1.0)
        rep_shell_16x16 = np.clip(rep_shell_scene[top : top + ps, left : left + ps].copy(), 0.0, 1.0)
        crop_box = (left, top, ps, ps)
        return overlay_scene, crop_16x16, rep_shell_16x16, crop_box

    def _sample_std_diameter(self) -> float:
        """Sample a standard object diameter across small, medium, and large ranges."""
        bucket = int(np.random.choice([0, 1, 2], p=[0.35, 0.35, 0.30]))
        if bucket == 0:
            return float(np.random.uniform(self.MIN_STD_DIAMETER, 15.0))
        if bucket == 1:
            return float(np.random.uniform(15.0, 42.0))
        return float(np.random.uniform(42.0, self.MAX_STD_DIAMETER))

    def _build_std_obj_list(self, n_std: int):
        std_objs = []
        for _ in range(n_std):
            d = self._sample_std_diameter()
            std_objs.append({
                "rgba": self._make_object_sprite(d, kind="std", canvas_size=32),
                "diameter": d,
                "size_text": f"d={d:.1f}",
            })
        return std_objs

    def _build_scene_record(self, want_positive: bool, index: int, neg_slot: int = 0):
        """Build a single column record for either a positive or negative sample."""
        bg_16x16 = self._get_single_background_rgb()

        if want_positive:
            n_std = int(np.random.choice([1, 2, 3], p=[0.35, 0.40, 0.25]))
            std_objs = self._build_std_obj_list(n_std)
            diam_rep = float(np.random.uniform(36.0, self.MAX_REP_DIAMETER))
            rep_obj = {
                "rgba": self._make_object_sprite(diam_rep, kind="focus", canvas_size=32),
                "diameter": diam_rep,
                "size_text": f"d={diam_rep:.1f}",
            }

            overlay_scene, crop_16x16, rep_shell_16x16, crop_box = self._compose_scene_and_crop_16x16(
                bg_16x16=bg_16x16,
                std_objs=std_objs,
                rep_obj=rep_obj,
                want_positive=True,
            )
            for _ in range(25):
                if self._has_center_10x10_shell(rep_shell_16x16):
                    break
                diam_rep = float(np.random.uniform(36.0, self.MAX_REP_DIAMETER))
                rep_obj = {
                    "rgba": self._make_object_sprite(diam_rep, kind="focus", canvas_size=32),
                    "diameter": diam_rep,
                    "size_text": f"d={diam_rep:.1f}",
                }
                overlay_scene, crop_16x16, rep_shell_16x16, crop_box = self._compose_scene_and_crop_16x16(
                    bg_16x16=bg_16x16,
                    std_objs=std_objs,
                    rep_obj=rep_obj,
                    want_positive=True,
                )

            is_pos = self._has_center_10x10_shell(rep_shell_16x16)
            if not is_pos:
                rep_shell_16x16 = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
        else:
            neg_variant = neg_slot % 3
            if neg_variant == 0:
                std_objs = []
                rep_obj = None
            elif neg_variant == 1:
                n_std = int(np.random.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
                std_objs = self._build_std_obj_list(n_std)
                diam_rep = float(np.random.uniform(48.0, self.MAX_REP_DIAMETER))
                rep_obj = {
                    "rgba": self._make_object_sprite(diam_rep, kind="focus", canvas_size=32),
                    "diameter": diam_rep,
                    "size_text": f"d={diam_rep:.1f}",
                }
            else:
                n_std = int(np.random.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))
                std_objs = self._build_std_obj_list(n_std)
                diam_rep = float(np.random.uniform(24.0, 48.0))
                rep_obj = {
                    "rgba": self._make_object_sprite(diam_rep, kind="focus", canvas_size=32),
                    "diameter": diam_rep,
                    "size_text": f"d={diam_rep:.1f}",
                }

            overlay_scene, crop_16x16, rep_shell_16x16, crop_box = self._compose_scene_and_crop_16x16(
                bg_16x16=bg_16x16,
                std_objs=std_objs,
                rep_obj=rep_obj,
                want_positive=False,
                neg_variant=neg_variant,
            )

            if self._has_center_10x10_shell(rep_shell_16x16):
                rep_obj = None
                overlay_scene, crop_16x16, rep_shell_16x16, crop_box = self._compose_scene_and_crop_16x16(
                    bg_16x16=bg_16x16,
                    std_objs=[],
                    rep_obj=None,
                    want_positive=False,
                    neg_variant=0,
                )

            rep_shell_16x16 = np.zeros((self.patch_size, self.patch_size), dtype=np.float32)
            is_pos = False

        tag = "POS" if is_pos else "NEG"

        return {
            "index": index,
            "tag": tag,
            "bg_16x16": bg_16x16,
            "std_objs": std_objs,
            "rep_obj": rep_obj,
            "overlay_scene": overlay_scene,
            "crop_16x16": crop_16x16,
            "rep_shell_16x16": rep_shell_16x16,
            "crop_box": crop_box,
        }

    def collect_balanced_samples(self):
        """Generate n_total samples following the 10-column positive/negative schedule."""
        items = []
        sched_len = len(self.PATTERN_SCHEDULE_10)
        neg_counter = 0
        for i in range(self.n_total):
            want_pos = self.PATTERN_SCHEDULE_10[i % sched_len]
            if not want_pos:
                items.append(self._build_scene_record(want_positive=False, index=i, neg_slot=neg_counter))
                neg_counter += 1
            else:
                items.append(self._build_scene_record(want_positive=True, index=i))
        return items

    @staticmethod
    def _style_empty_ax(ax):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#181b20")
        for sp in ax.spines.values():
            sp.set_edgecolor("#2a2f37")
            sp.set_linewidth(0.7)

    def _render_overview_png(self, page_items, page_idx, total_pages, out_path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = len(page_items)
        rows = 8
        fig, axes = plt.subplots(
            nrows=rows,
            ncols=cols,
            figsize=(max(16.0, cols * 1.85), 13.8),
            dpi=150,
        )
        fig.patch.set_facecolor("#121417")

        if cols == 1:
            axes = np.expand_dims(axes, axis=1)

        row_labels = [
            "1. Background",
            "2. Std. Obj 1\n(d=3-64)",
            "3. Std. Obj 2\n(d=3-64)",
            "4. Std. Obj 3\n(d=3-64)",
            "5. Rep. Object\n(d=20-64)",
            f"6. Overlay\n({self.scene_size}x{self.scene_size})",
            f"7. Crop\n({self.patch_size}x{self.patch_size})",
            "8. Rep. Shell\n(POS only)",
        ]

        for c in range(cols):
            item = page_items[c]
            sample_no = item["index"] + 1
            tag = item["tag"]
            hdr_color = "#7ee787" if tag == "POS" else "#ff7b72"

            for r in range(rows):
                ax = axes[r, c]
                self._style_empty_ax(ax)

                if c == 0:
                    ax.set_ylabel(
                        row_labels[r],
                        color="#f0f4f8",
                        fontsize=8.2,
                        fontweight="bold",
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=12,
                    )

                if r == 0:
                    ax.set_title(f"#{sample_no} [{tag}]", color=hdr_color, fontsize=8.8, fontweight="bold", pad=5)
                    ax.imshow(item["bg_16x16"], interpolation="nearest")

                elif r in (1, 2, 3):
                    slot_idx = r - 1
                    if slot_idx < len(item["std_objs"]):
                        obj_info = item["std_objs"][slot_idx]
                        ax.imshow(obj_info["rgba"], interpolation="bilinear")
                        ax.set_xlabel(obj_info["size_text"], color="#cfd6df", fontsize=7.2, labelpad=2)

                elif r == 4:
                    if item["rep_obj"] is not None:
                        ax.imshow(item["rep_obj"]["rgba"], interpolation="bilinear")
                        ax.set_xlabel(item["rep_obj"]["size_text"], color="#7ee787", fontsize=7.2, labelpad=2)

                elif r == 5:
                    ax.imshow(item["overlay_scene"], interpolation="bilinear")
                    bx, by, bw, bh = item["crop_box"]
                    rect = Rectangle(
                        (bx - 0.5, by - 0.5),
                        bw,
                        bh,
                        fill=False,
                        edgecolor="#58a6ff",
                        linewidth=1.1,
                    )
                    ax.add_patch(rect)

                elif r == 6:
                    ax.imshow(item["crop_16x16"], interpolation="nearest")

                elif r == 7:
                    if tag == "POS":
                        ax.imshow(
                            item["rep_shell_16x16"],
                            cmap="magma",
                            vmin=0.0,
                            vmax=1.0,
                            interpolation="nearest",
                        )

        fig.suptitle(
            f"Auroray Synthetic Pipeline ({page_idx + 1}/{total_pages}) — 10 Samples/PNG (POS 7 : NEG 3, Center 10x10 Rule)",
            color="#ffffff",
            fontsize=11.5,
            fontweight="bold",
            y=0.985,
        )
        plt.subplots_adjust(left=0.14, right=0.99, top=0.935, bottom=0.03, wspace=0.16, hspace=0.42)

        out_abs = os.path.abspath(out_path)
        fig.savefig(out_abs, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        self.log_func(f"[PREVIEW] Saved overview PNG ({page_idx + 1}/{total_pages}) to {out_abs}")
        return out_abs

    def save_overview_pngs(self, output_paths=None):
        """Render and save all overview PNG pages."""
        try:
            import matplotlib  # noqa: F401
        except ImportError as e:
            raise RuntimeError("matplotlib is required to render overview PNGs.") from e

        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.generator._prepare_pools(log_func=self.log_func)
        all_items = self.collect_balanced_samples()

        if output_paths is None:
            output_paths = [
                os.path.join(self.preview_dir, f"synthetic_overview_{i + 1}.png")
                for i in range(self.n_pngs)
            ]

        saved = []
        for p_idx in range(self.n_pngs):
            start = p_idx * self.n_cols_per_png
            end = start + self.n_cols_per_png
            chunk = all_items[start:end]
            if not chunk:
                continue
            out_path = output_paths[p_idx] if p_idx < len(output_paths) else os.path.join(
                self.preview_dir, f"synthetic_overview_{p_idx + 1}.png"
            )
            saved.append(self._render_overview_png(chunk, p_idx, self.n_pngs, out_path))

        return saved

    def save_overview_png(self, output_path=None):
        paths = [output_path] if output_path else None
        saved = self.save_overview_pngs(output_paths=paths)
        return saved[0] if saved else None