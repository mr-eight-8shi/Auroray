import argparse
import os
import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


class PatchPipelineVisualizer:
    """Visualize an input image, sampled patch cells, and full output map in a single PNG."""

    def __init__(
        self,
        v1_model=None,
        patch_size: int = 16,
        stride: int = 5,
        n_samples: int = 20,
        seed: int = 42,
        patch_fn=None,
        full_output_fn=None,
        figsize=(19.5, 7.8),
        dpi: int = 200,
        title_text: str = "V1Filter Patch-wise Transformation & Full Output (16x16x3 -> 16x16)",
    ):
        self.v1_model = v1_model
        self.patch_size = int(patch_size)
        self.stride = max(1, int(stride))
        self.n_samples = max(1, int(n_samples))
        self.seed = int(seed)
        self.patch_fn = patch_fn if callable(patch_fn) else self._build_default_patch_fn()
        self.full_output_fn = full_output_fn if callable(full_output_fn) else self._build_default_full_fn()
        self.figsize = figsize
        self.dpi = int(dpi)
        self.title_text = title_text

    def _build_default_patch_fn(self):
        if self.v1_model is not None:
            model = self.v1_model
            model.eval()
            device = getattr(model, "device", next(model.parameters()).device)

            def _v1_patch_transform(patch_rgb_01: np.ndarray) -> np.ndarray:
                patch_u8 = np.clip(np.asarray(patch_rgb_01, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
                patch_hsv_01 = cv2.cvtColor(patch_u8, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0
                feat_np = model._compute_patch_features_np(patch_hsv_01)
                feat_t = torch.tensor(feat_np, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    prob_grid = model.predict_proba_grid(feat_t)[0]
                return np.clip(prob_grid.detach().cpu().numpy(), 0.0, 1.0).astype(np.float32)

            return _v1_patch_transform

        return self.default_patch_transform

    def _build_default_full_fn(self):
        if self.v1_model is not None:
            model = self.v1_model
            model.eval()
            orig_stride = getattr(model, "default_stride", None)
            stride = self.stride

            def _v1_full_transform(img_rgb_01: np.ndarray) -> np.ndarray:
                img_u8 = np.clip(np.asarray(img_rgb_01, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
                pil_img = Image.fromarray(img_u8, mode="RGB")
                if orig_stride is not None:
                    model.default_stride = stride
                try:
                    conf_map = model.patch_filter_all(pil_img)
                finally:
                    if orig_stride is not None:
                        model.default_stride = orig_stride
                return np.clip(np.asarray(conf_map, dtype=np.float32), 0.0, 1.0)

            return _v1_full_transform

        return None

    @staticmethod
    def default_patch_transform(patch_16x16x3: np.ndarray) -> np.ndarray:
        gray = (
            0.299 * patch_16x16x3[..., 0]
            + 0.587 * patch_16x16x3[..., 1]
            + 0.114 * patch_16x16x3[..., 2]
        )
        gy, gx = np.gradient(gray)
        mag = np.hypot(gx, gy)
        if mag.max() > 1e-6:
            mag = mag / mag.max()
        return np.clip(mag, 0.0, 1.0).astype(np.float32)

    def compute_full_output(self, img_rgb: np.ndarray) -> np.ndarray:
        """Compute full-image output map."""
        if callable(self.full_output_fn):
            return np.clip(np.asarray(self.full_output_fn(img_rgb), dtype=np.float32), 0.0, 1.0)

        h, w, _ = img_rgb.shape
        ps = self.patch_size
        st = self.stride

        acc = np.zeros((h, w), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)

        ys = list(range(0, max(1, h - ps + 1), st))
        xs = list(range(0, max(1, w - ps + 1), st))
        if ys[-1] != max(0, h - ps):
            ys.append(max(0, h - ps))
        if xs[-1] != max(0, w - ps):
            xs.append(max(0, w - ps))

        for y in ys:
            for x in xs:
                p = img_rgb[y : y + ps, x : x + ps]
                if p.shape[0] < ps or p.shape[1] < ps:
                    p = np.pad(
                        p,
                        ((0, max(0, ps - p.shape[0])), (0, max(0, ps - p.shape[1])), (0, 0)),
                        mode="edge",
                    )
                out_p = self.patch_fn(p)[: min(ps, h - y), : min(ps, w - x)]
                acc[y : y + out_p.shape[0], x : x + out_p.shape[1]] += out_p
                cnt[y : y + out_p.shape[0], x : x + out_p.shape[1]] += 1.0

        return np.clip(acc / np.maximum(cnt, 1.0), 0.0, 1.0)

    def sample_patch_coords(self, h: int, w: int):
        """Sample n_samples patch top-left coordinates (x0, y0) with limited overlap."""
        rng = np.random.default_rng(self.seed)
        ps = self.patch_size
        max_x = max(0, w - ps)
        max_y = max(0, h - ps)

        coords = []
        attempts = 0
        while len(coords) < self.n_samples and attempts < 1500:
            attempts += 1
            x0 = int(rng.integers(0, max_x + 1))
            y0 = int(rng.integers(0, max_y + 1))
            if all(abs(x0 - cx) >= ps * 0.65 or abs(y0 - cy) >= ps * 0.65 for cx, cy in coords):
                coords.append((x0, y0))

        while len(coords) < self.n_samples:
            coords.append((int(rng.integers(0, max_x + 1)), int(rng.integers(0, max_y + 1))))

        return coords[: self.n_samples]

    def _extract_patch(self, img_rgb: np.ndarray, x0: int, y0: int) -> np.ndarray:
        """Extract a patch_size x patch_size x 3 patch starting at (x0, y0)."""
        h, w, _ = img_rgb.shape
        ps = self.patch_size
        patch = img_rgb[y0 : y0 + ps, x0 : x0 + ps]
        if patch.shape[0] < ps or patch.shape[1] < ps:
            patch = np.pad(
                patch,
                ((0, max(0, ps - patch.shape[0])), (0, max(0, ps - patch.shape[1])), (0, 0)),
                mode="edge",
            )
        return np.clip(patch, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _style_ax(ax, bg_color: str = "#181b20", edge_color: str = "#2a2f37"):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(bg_color)
        for sp in ax.spines.values():
            sp.set_edgecolor(edge_color)
            sp.set_linewidth(0.8)

    @staticmethod
    def make_synthetic_fallback_image(h: int = 160, w: int = 240) -> np.ndarray:
        """Generate a synthetic demo image when no input path is provided."""
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = 0.55 + 0.20 * np.sin(xx * 0.04) * np.cos(yy * 0.04)
        img = np.stack([bg * 0.8, bg, bg * 1.1], axis=-1)
        mask = ((xx - w * 0.52) / 48.0) ** 2 + ((yy - h * 0.52) / 36.0) ** 2 <= 1.0
        img[mask] = np.array([0.85, 0.35, 0.25], dtype=np.float32)
        return np.clip(img, 0.0, 1.0)

    @staticmethod
    def load_image_rgb(path: str) -> np.ndarray:
        arr = plt.imread(path)[..., :3].astype(np.float32)
        return arr / 255.0 if arr.max() > 1.0 else arr

    @staticmethod
    def load_output_map(path: str) -> np.ndarray:
        if path.endswith(".npy"):
            return np.load(path).astype(np.float32)
        arr = plt.imread(path).astype(np.float32)
        return arr / 255.0 if arr.max() > 1.0 else arr

    def render(
        self,
        img_rgb: np.ndarray,
        full_output: np.ndarray = None,
        coords=None,
        out_path: str = "space/patch_pipeline_overview.png",
    ) -> str:
        img_rgb = np.clip(np.asarray(img_rgb, dtype=np.float32), 0.0, 1.0)
        if full_output is None:
            full_output = self.compute_full_output(img_rgb)
        else:
            full_output = np.clip(np.asarray(full_output, dtype=np.float32), 0.0, 1.0)

        h, w, _ = img_rgb.shape
        ps = self.patch_size
        if coords is None:
            coords = self.sample_patch_coords(h, w)
        else:
            coords = list(coords)[: self.n_samples]

        total = len(coords)
        n_cols = 10
        n_subrows = max(1, (total + n_cols - 1) // n_cols)

        patches_in = []
        patches_out = []
        for x0, y0 in coords:
            p_in = self._extract_patch(img_rgb, x0, y0)
            patches_in.append(p_in)
            patches_out.append(self.patch_fn(p_in))

        fig = plt.figure(figsize=self.figsize, dpi=self.dpi)
        fig.patch.set_facecolor("#121417")

        outer = GridSpec(
            nrows=1,
            ncols=2,
            figure=fig,
            width_ratios=[1.15, 3.2],
            wspace=0.14,
            left=0.065,
            right=0.985,
            top=0.88,
            bottom=0.06,
        )

        left_gs = GridSpecFromSubplotSpec(nrows=2, ncols=1, subplot_spec=outer[0, 0], hspace=0.28)
        ax_orig = fig.add_subplot(left_gs[0, 0])
        ax_final = fig.add_subplot(left_gs[1, 0])

        self._style_ax(ax_orig)
        ax_orig.imshow(img_rgb, interpolation="bilinear")
        ax_orig.set_title(
            f"Original Image & {ps}x{ps} Cells ({total})",
            color="#f0f4f8",
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )

        for gx in range(0, w, ps):
            ax_orig.axvline(gx - 0.5, color="#ffffff", alpha=0.12, linewidth=0.4)
        for gy in range(0, h, ps):
            ax_orig.axhline(gy - 0.5, color="#ffffff", alpha=0.12, linewidth=0.4)

        palette = plt.cm.tab20(np.linspace(0, 1, max(1, total)))
        for idx, (x0, y0) in enumerate(coords):
            col = palette[idx]
            rect = Rectangle(
                (x0 - 0.5, y0 - 0.5),
                ps,
                ps,
                fill=False,
                edgecolor=col,
                linewidth=1.4,
            )
            ax_orig.add_patch(rect)
            ax_orig.text(
                x0,
                max(2.0, y0 - 1.5),
                f"#{idx + 1}",
                color=col,
                fontsize=6.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="#121417", edgecolor="none", alpha=0.75),
            )

        self._style_ax(ax_final)
        if full_output.ndim == 2:
            ax_final.imshow(full_output, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
        else:
            ax_final.imshow(full_output, interpolation="nearest")
        ax_final.set_title("V1Filter Output Map", color="#7ee787", fontsize=9.5, fontweight="bold", pad=6)

        right_outer = GridSpecFromSubplotSpec(
            nrows=2,
            ncols=1,
            subplot_spec=outer[0, 1],
            hspace=0.28,
        )
        in_gs = GridSpecFromSubplotSpec(
            nrows=n_subrows,
            ncols=n_cols,
            subplot_spec=right_outer[0, 0],
            wspace=0.16,
            hspace=0.34,
        )
        out_gs = GridSpecFromSubplotSpec(
            nrows=n_subrows,
            ncols=n_cols,
            subplot_spec=right_outer[1, 0],
            wspace=0.16,
            hspace=0.34,
        )

        for idx in range(total):
            x0, y0 = coords[idx]
            r = idx // n_cols
            c = idx % n_cols
            col = palette[idx]

            ax_in = fig.add_subplot(in_gs[r, c])
            self._style_ax(ax_in, edge_color=col)
            ax_in.imshow(patches_in[idx], interpolation="nearest")
            ax_in.set_title(f"#{idx + 1} ({x0},{y0})", color=col, fontsize=7.0, fontweight="bold", pad=3)
            if c == 0:
                ax_in.set_ylabel(
                    f"Input {r + 1}\n({ps}x{ps}x3)",
                    color="#f0f4f8",
                    fontsize=7.6,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                )

            ax_out = fig.add_subplot(out_gs[r, c])
            self._style_ax(ax_out, edge_color=col)
            p_out = patches_out[idx]
            if p_out.ndim == 2:
                ax_out.imshow(p_out, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
            else:
                ax_out.imshow(p_out, interpolation="nearest")
            ax_out.set_title(f"#{idx + 1} ({x0},{y0})", color=col, fontsize=7.0, fontweight="bold", pad=3)
            if c == 0:
                ax_out.set_ylabel(
                    f"Output {r + 1}\n({ps}x{ps})",
                    color="#7ee787",
                    fontsize=7.6,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                )

        for empty_idx in range(total, n_subrows * n_cols):
            r = empty_idx // n_cols
            c = empty_idx % n_cols
            ax_e1 = fig.add_subplot(in_gs[r, c])
            ax_e2 = fig.add_subplot(out_gs[r, c])
            ax_e1.axis("off")
            ax_e2.axis("off")

        fig.suptitle(self.title_text, color="#ffffff", fontsize=11.5, fontweight="bold", y=0.965)

        out_abs = os.path.abspath(out_path)
        os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
        fig.savefig(out_abs, dpi=self.dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        return out_abs


def main():
    parser = argparse.ArgumentParser(description="Generate 16x16 patch transformation overview figure.")
    parser.add_argument("--input", type=str, default=None, help="Path to original RGB image.")
    parser.add_argument("--output-map", type=str, default=None, help="Optional precomputed full output image/npy.")
    parser.add_argument("--out", type=str, default="space/patch_pipeline_overview.png", help="Output PNG path.")
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_rgb = (
        PatchPipelineVisualizer.load_image_rgb(args.input)
        if (args.input and os.path.exists(args.input))
        else PatchPipelineVisualizer.make_synthetic_fallback_image()
    )
    full_out = (
        PatchPipelineVisualizer.load_output_map(args.output_map)
        if (args.output_map and os.path.exists(args.output_map))
        else None
    )

    visualizer = PatchPipelineVisualizer(
        v1_model=None,
        patch_size=args.patch_size,
        stride=args.stride,
        n_samples=args.n_samples,
        seed=args.seed,
    )
    saved = visualizer.render(img_rgb=img_rgb, full_output=full_out, out_path=args.out)
    print(f"Saved: {saved}")


if __name__ == "__main__":
    main()