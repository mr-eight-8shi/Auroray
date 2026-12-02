import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


class BackgroundDataHelper:
    """GPU-accelerated helper for generating gas/liquid/light/grass/gravel/ripple/fine-texture backgrounds."""

    NEGATIVE_SUBPATTERNS = [
        "neg_bg_only",
    ]
    NEGATIVE_WEIGHTS = {
        "neg_bg_only": 1.0,
    }

    BG_MODES = [
        "solid",
        "near_solid_grad",
        "linear_grad",
        "radial_grad",
        "light_source",
        "gas_wisp",
        "fluid_current",
        "liquid_caustic",
        "grass_lines",
        "gravel_pebbles",
        "water_ripple",
        "fine_noise_weave",
    ]

    MODE_WEIGHTS = {
        "solid": 0.75,
        "near_solid_grad": 1.2,
        "linear_grad": 1.0,
        "radial_grad": 1.0,
        "light_source": 1.4,
        "gas_wisp": 1.4,
        "fluid_current": 1.3,
        "liquid_caustic": 1.2,
        "grass_lines": 1.9,
        "gravel_pebbles": 1.8,
        "water_ripple": 1.6,
        "fine_noise_weave": 1.8,
    }

    def __init__(
        self,
        patch_size=16,
        cache_dir="./space/cache/v1_filter",
        preview_dir="./space/model",
        grayscale_prob=0.45,
        device=None,
    ):
        self.patch_size = int(patch_size)
        self.center = self.patch_size // 2
        self.cache_dir = cache_dir
        self.preview_dir = preview_dir
        self.grayscale_prob = float(np.clip(grayscale_prob, 0.0, 1.0))

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ps = self.patch_size
        yy, xx = torch.meshgrid(
            torch.arange(ps, dtype=torch.float32, device=self.device),
            torch.arange(ps, dtype=torch.float32, device=self.device),
            indexing="ij",
        )
        self.register_grid_yy = yy
        self.register_grid_xx = xx
        self._gauss_kernel_cache = {}

        self.pattern_registry = {
            "neg_bg_only": self._gen_neg_bg_only,
        }

        modes = [m for m in self.BG_MODES if m in self.MODE_WEIGHTS]
        w = np.array([self.MODE_WEIGHTS[m] for m in modes], dtype=np.float64)
        self._modes = modes
        self._mode_to_id = {m: i for i, m in enumerate(modes)}
        self._probs = w / w.sum()
        self._probs_torch = torch.tensor(self._probs, dtype=torch.float32, device=self.device)

    @staticmethod
    def rgb01_to_hsv01(rgb_patch):
        rgb_u8 = np.clip(rgb_patch * 255.0, 0, 255).astype(np.uint8)
        hsv_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
        return hsv_u8.astype(np.float32) / 255.0

    @staticmethod
    def batch_rgb01_to_hsv01_torch(rgb_bchw):
        """Convert (B, 3, H, W) float32 [0, 1] RGB tensor to (B, H, W, 3) float32 [0, 1] HSV on GPU."""
        eps = 1e-6
        r = rgb_bchw[:, 0]
        g = rgb_bchw[:, 1]
        b = rgb_bchw[:, 2]

        v = torch.maximum(torch.maximum(r, g), b)
        c_min = torch.minimum(torch.minimum(r, g), b)
        diff = v - c_min

        s = torch.where(v > eps, diff / (v + eps), torch.zeros_like(v))

        h = torch.zeros_like(v)
        mask_r = (diff > eps) & (v == r)
        mask_g = (diff > eps) & (v == g) & (~mask_r)
        mask_b = (diff > eps) & (~mask_r) & (~mask_g)

        h = torch.where(mask_r, ((g - b) / (diff + eps)) % 6.0, h)
        h = torch.where(mask_g, ((b - r) / (diff + eps)) + 2.0, h)
        h = torch.where(mask_b, ((r - g) / (diff + eps)) + 4.0, h)
        h = (h / 6.0) % 1.0

        return torch.clamp(torch.stack([h, s, v], dim=-1), 0.0, 1.0)

    def _get_gaussian_kernel_2d(self, kernel_size, sigma, dtype, device):
        # Round sigma to avoid cache misses from floating-point drift.
        sigma_key = round(float(sigma), 6)
        key = (int(kernel_size), sigma_key, str(dtype), str(device))
        cached = self._gauss_kernel_cache.get(key)
        if cached is not None:
            return cached
        radius = int(kernel_size) // 2
        coords = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
        g1d = torch.exp(-(coords ** 2) / (2.0 * (sigma_key ** 2)))
        g1d = g1d / g1d.sum()
        k2d = (g1d[:, None] * g1d[None, :]).view(1, 1, int(kernel_size), int(kernel_size))
        self._gauss_kernel_cache[key] = k2d
        return k2d

    def _gaussian_blur_bchw(self, x, kernel_size=3, sigma=0.8):
        radius = kernel_size // 2
        k2d = self._get_gaussian_kernel_2d(kernel_size, sigma, x.dtype, x.device)
        c = x.shape[1]
        weight = k2d.expand(c, 1, kernel_size, kernel_size)
        padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
        return F.conv2d(padded, weight, groups=c)

    def _to_grayscale_variant_batch(self, rgb_bchw, prob=None):
        p = self.grayscale_prob if prob is None else float(prob)
        b = rgb_bchw.shape[0]
        apply_mask = torch.rand((b, 1, 1, 1), device=self.device) < p
        if not apply_mask.any():
            return rgb_bchw

        gray = (
            0.299 * rgb_bchw[:, 0:1]
            + 0.587 * rgb_bchw[:, 1:2]
            + 0.114 * rgb_bchw[:, 2:3]
        ).expand_as(rgb_bchw)

        g_scale = torch.rand((b, 1, 1, 1), device=self.device) * 0.45 + 0.85
        g_shift = (torch.rand((b, 1, 1, 1), device=self.device) - 0.5) * 0.14
        gray = torch.clamp((gray - 0.5) * g_scale + 0.5 + g_shift, 0.02, 0.98)

        soft_mask = torch.rand((b, 1, 1, 1), device=self.device) < 0.20
        gray_mixed = torch.where(soft_mask, rgb_bchw * 0.10 + gray * 0.90, gray)
        return torch.clamp(torch.where(apply_mask, gray_mixed, rgb_bchw), 0.0, 1.0)

    def _rand_color_batch(self, batch_size, low=0.05, high=0.95):
        return torch.rand((batch_size, 3, 1, 1), dtype=torch.float32, device=self.device) * (high - low) + low

    def _near_color_batch(self, base_col, spread):
        return torch.clamp(base_col + torch.randn_like(base_col) * spread, 0.0, 1.0)

    def _render_grass_lines_batch(self, batch_size):
        b = int(batch_size)
        ps = self.patch_size
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)

        base_hue_mode = torch.randint(0, 4, (b, 1, 1, 1), device=self.device)
        c_green = torch.tensor([0.16, 0.46, 0.24], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        c_olive = torch.tensor([0.32, 0.48, 0.26], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        c_dry = torch.tensor([0.46, 0.41, 0.22], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        c_savanna = torch.tensor([0.52, 0.46, 0.28], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        base_col = torch.where(
            base_hue_mode == 0,
            c_green,
            torch.where(base_hue_mode == 1, c_olive, torch.where(base_hue_mode == 2, c_dry, c_savanna)),
        )
        base_col = torch.clamp(base_col + torch.randn_like(base_col) * 0.07, 0.05, 0.85)
        bg_col = torch.clamp(base_col * 0.72, 0.03, 0.75)

        n_lines = max(32, (ps * ps) // 8)
        x0 = torch.rand((b, n_lines, 1, 1), device=self.device) * ps
        y0 = torch.rand((b, n_lines, 1, 1), device=self.device) * ps
        main_ang = (torch.rand((b, 1, 1, 1), device=self.device) - 0.5) * 1.3 - (0.5 * torch.pi)
        ang = main_ang + (torch.rand((b, n_lines, 1, 1), device=self.device) - 0.5) * 0.75
        length = torch.rand((b, n_lines, 1, 1), device=self.device) * (ps * 0.45) + 1.8
        half_w = torch.rand((b, n_lines, 1, 1), device=self.device) * 0.30 + 0.25

        shade_delta = (torch.rand((b, n_lines, 3, 1, 1), device=self.device) - 0.5) * 0.20
        line_cols = torch.clamp(base_col.unsqueeze(1) + shade_delta, 0.04, 0.92)

        dx_seg = torch.cos(ang) * length
        dy_seg = torch.sin(ang) * length
        seg_len2 = torch.clamp(dx_seg ** 2 + dy_seg ** 2, min=1e-4)

        px = xx.unsqueeze(1) - x0
        py = yy.unsqueeze(1) - y0
        t_proj = torch.clamp((px * dx_seg + py * dy_seg) / seg_len2, 0.0, 1.0)
        proj_x = x0 + t_proj * dx_seg
        proj_y = y0 + t_proj * dy_seg
        dist = torch.sqrt((xx.unsqueeze(1) - proj_x) ** 2 + (yy.unsqueeze(1) - proj_y) ** 2)

        w_lines = torch.clamp(1.0 - dist / (half_w + 0.30), 0.0, 1.0)
        w_sum = w_lines.sum(dim=1, keepdim=True)
        w_norm = torch.where(w_sum > 1e-6, w_lines / torch.clamp(w_sum, min=1e-6), w_lines)
        fg_col = (w_norm.unsqueeze(2) * line_cols).sum(dim=1)
        blend = torch.clamp(w_sum, 0.0, 1.0)
        rgb = bg_col * (1.0 - blend) + fg_col * blend

        rgb = self._gaussian_blur_bchw(rgb, kernel_size=3, sigma=0.50)
        return torch.clamp(rgb, 0.0, 1.0)

    def _render_gravel_pebbles_batch(self, batch_size):
        b = int(batch_size)
        ps = self.patch_size
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)

        base_col = self._rand_color_batch(b, 0.14, 0.80)
        bg_col = torch.clamp(base_col * 0.68, 0.04, 0.72)

        n_stones = max(22, (ps * ps) // 11)
        sx = torch.rand((b, n_stones, 1, 1), device=self.device) * ps
        sy = torch.rand((b, n_stones, 1, 1), device=self.device) * ps
        sr = torch.rand((b, n_stones, 1, 1), device=self.device) * (ps * 0.14) + 0.65
        aspect = torch.rand((b, n_stones, 1, 1), device=self.device) * 0.75 + 0.70
        ang = torch.rand((b, n_stones, 1, 1), device=self.device) * (2.0 * torch.pi)

        delta = (torch.rand((b, n_stones, 3, 1, 1), device=self.device) - 0.5) * 0.24
        stone_cols = torch.clamp(base_col.unsqueeze(1) + delta, 0.04, 0.94)

        dx = xx.unsqueeze(1) - sx
        dy = yy.unsqueeze(1) - sy
        cos_a = torch.cos(ang)
        sin_a = torch.sin(ang)
        u = dx * cos_a + dy * sin_a
        v = -dx * sin_a + dy * cos_a
        d_ell = torch.sqrt((u / (sr * aspect)) ** 2 + (v / (sr / aspect)) ** 2)
        m_stones = torch.clamp(1.2 - d_ell, 0.0, 1.0)

        m_sum = m_stones.sum(dim=1, keepdim=True)
        m_norm = torch.where(m_sum > 1e-6, m_stones / torch.clamp(m_sum, min=1e-6), m_stones)
        fg_col = (m_norm.unsqueeze(2) * stone_cols).sum(dim=1)
        blend = torch.clamp(m_sum, 0.0, 1.0)
        rgb = bg_col * (1.0 - blend) + fg_col * blend

        rgb = self._gaussian_blur_bchw(rgb, kernel_size=3, sigma=0.60)
        return torch.clamp(rgb, 0.0, 1.0)

    def _render_water_ripple_batch(self, batch_size):
        b = int(batch_size)
        ps = self.patch_size
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)

        c1 = self._rand_color_batch(b, 0.12, 0.85)
        c2 = self._near_color_batch(c1, 0.18)

        cx1 = torch.rand((b, 1, 1), device=self.device) * ps
        cy1 = torch.rand((b, 1, 1), device=self.device) * ps
        cx2 = torch.rand((b, 1, 1), device=self.device) * ps
        cy2 = torch.rand((b, 1, 1), device=self.device) * ps

        r1 = torch.sqrt((xx - cx1) ** 2 + (yy - cy1) ** 2)
        r2 = torch.sqrt((xx - cx2) ** 2 + (yy - cy2) ** 2)
        freq1 = torch.rand((b, 1, 1), device=self.device) * 1.6 + 1.2
        freq2 = torch.rand((b, 1, 1), device=self.device) * 1.6 + 1.2
        phase = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)

        ripple = 0.5 * (torch.sin(r1 * freq1 + phase) + torch.cos(r2 * freq2 - phase * 0.7))
        t = torch.clamp(0.5 + 0.5 * ripple, 0.0, 1.0).unsqueeze(1)
        rgb = (1.0 - t) * c1 + t * c2
        rgb = self._gaussian_blur_bchw(rgb, kernel_size=3, sigma=0.70)
        return torch.clamp(rgb, 0.0, 1.0)

    def _render_fine_noise_weave_batch(self, batch_size):
        b = int(batch_size)
        ps = self.patch_size
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)

        c1 = self._rand_color_batch(b, 0.10, 0.85)
        c2 = self._near_color_batch(c1, 0.16)

        ang = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        cos_a = torch.cos(ang)
        sin_a = torch.sin(ang)
        u = xx * cos_a + yy * sin_a
        v = -xx * sin_a + yy * cos_a

        f_hi = torch.rand((b, 1, 1), device=self.device) * 2.5 + 2.5
        wave = 0.5 + 0.5 * torch.sin(u * f_hi + torch.sin(v * 1.8) * 1.2)
        fine_n = torch.rand((b, 1, ps, ps), device=self.device)
        mix_t = torch.clamp(0.65 * wave.unsqueeze(1) + 0.35 * fine_n, 0.0, 1.0)

        rgb = (1.0 - mix_t) * c1 + mix_t * c2
        rgb = self._gaussian_blur_bchw(rgb, kernel_size=3, sigma=0.45)
        return torch.clamp(rgb, 0.0, 1.0)

    def _render_bg_mode_batch(self, batch_size, bg_mode):
        b = int(batch_size)
        if bg_mode == "grass_lines":
            return self._render_grass_lines_batch(b)
        if bg_mode == "gravel_pebbles":
            return self._render_gravel_pebbles_batch(b)
        if bg_mode == "water_ripple":
            return self._render_water_ripple_batch(b)
        if bg_mode == "fine_noise_weave":
            return self._render_fine_noise_weave_batch(b)

        ps = self.patch_size
        c = float(self.center)
        denom = max(1.0, float(ps - 1))
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)

        c1 = self._rand_color_batch(b, 0.06, 0.94)

        if bg_mode == "solid":
            rgb = c1.expand(b, 3, ps, ps).clone()

        elif bg_mode == "near_solid_grad":
            spread = torch.rand((b, 1, 1, 1), device=self.device) * 0.045 + 0.025
            c2 = self._near_color_batch(c1, spread)
            angle = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            proj = ((xx - c) * torch.cos(angle) + (yy - c) * torch.sin(angle)) / max(1.0, ps * 0.9)
            t = torch.clamp(0.5 + 0.5 * proj, 0.0, 1.0).unsqueeze(1)
            rgb = (1.0 - t) * c1 + t * c2

        elif bg_mode == "linear_grad":
            spread = torch.rand((b, 1, 1, 1), device=self.device) * 0.16 + 0.08
            c2 = self._near_color_batch(c1, spread)
            angle = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            proj = ((xx - c) * torch.cos(angle) + (yy - c) * torch.sin(angle)) / max(1.0, ps * 0.85)
            t = torch.clamp(0.5 + 0.5 * proj, 0.0, 1.0).unsqueeze(1)
            rgb = (1.0 - t) * c1 + t * c2

        elif bg_mode == "radial_grad":
            spread = torch.rand((b, 1, 1, 1), device=self.device) * 0.17 + 0.08
            c2 = self._near_color_batch(c1, spread)
            lx = torch.rand((b, 1, 1), device=self.device) * denom
            ly = torch.rand((b, 1, 1), device=self.device) * denom
            rad = torch.clamp(torch.rand((b, 1, 1), device=self.device) * (ps * 0.8) + ps * 0.5, min=1.0)
            r = torch.sqrt((xx - lx) ** 2 + (yy - ly) ** 2) / rad
            t = torch.clamp(r, 0.0, 1.0).unsqueeze(1)
            rgb = (1.0 - t) * c1 + t * c2

        elif bg_mode == "light_source":
            sx = torch.rand((b, 1, 1), device=self.device) * (ps + 1.0) - 1.0
            sy = torch.rand((b, 1, 1), device=self.device) * (ps + 1.0) - 1.0
            sigma = torch.rand((b, 1, 1), device=self.device) * (ps * 0.8) + ps * 0.35
            power = torch.rand((b, 1, 1), device=self.device) * 1.4 + 1.2
            glow = torch.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * (sigma ** 2)))
            light_offset = torch.tensor([0.38, 0.38, 0.32], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
            light_col = torch.clamp(c1 + light_offset, 0.0, 1.0)
            ambient = c1.expand(b, 3, ps, ps)
            g_mask = torch.clamp(glow * power, 0.0, 0.96).unsqueeze(1)
            rgb = ambient + (light_col - ambient) * g_mask

        elif bg_mode == "gas_wisp":
            c2 = self._near_color_batch(c1, 0.14)
            phase1 = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            phase2 = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            f1 = torch.rand((b, 1, 1), device=self.device) * 0.7 + 0.4
            f2 = torch.rand((b, 1, 1), device=self.device) * 0.8 + 0.5
            wave = (
                0.55 * torch.sin((xx / denom) * torch.pi * f1 + (yy / denom) * torch.pi * f2 + phase1)
                + 0.45 * torch.cos((xx / denom) * torch.pi * (f2 + 0.4) - (yy / denom) * torch.pi * f1 + phase2)
            )
            wisp = torch.clamp(0.5 + 0.5 * wave, 0.0, 1.0)
            wisp = self._gaussian_blur_bchw(wisp.unsqueeze(1), kernel_size=5, sigma=1.4)
            rgb = (1.0 - wisp) * c1 + wisp * c2

        elif bg_mode == "fluid_current":
            c2 = self._near_color_batch(c1, 0.16)
            ang = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            cos_a = torch.cos(ang)
            sin_a = torch.sin(ang)
            u = (xx - c) * cos_a + (yy - c) * sin_a
            v = -(xx - c) * sin_a + (yy - c) * cos_a
            warp_amp = torch.rand((b, 1, 1), device=self.device) * 1.4 + 0.8
            warp_f1 = torch.rand((b, 1, 1), device=self.device) * 0.5 + 0.35
            warp_f2 = torch.rand((b, 1, 1), device=self.device) * 0.5 + 0.45
            warp = v + warp_amp * torch.sin(u * warp_f1)
            t = torch.clamp(0.5 + 0.5 * torch.sin(warp * warp_f2), 0.0, 1.0)
            t = self._gaussian_blur_bchw(t.unsqueeze(1), kernel_size=5, sigma=1.2)
            rgb = (1.0 - t) * c1 + t * c2

        else:
            c2 = self._near_color_batch(c1, 0.15)
            p1 = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            p2 = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            f1 = torch.rand((b, 1, 1), device=self.device) * 0.6 + 0.5
            f2 = torch.rand((b, 1, 1), device=self.device) * 0.6 + 0.5
            caustic = torch.abs(torch.sin(xx * f1 + p1) + torch.cos(yy * f2 + p2)) * 0.5
            caustic = self._gaussian_blur_bchw(torch.clamp(caustic, 0.0, 1.0).unsqueeze(1), kernel_size=5, sigma=1.2)
            rgb = (1.0 - 0.65 * caustic) * c1 + (0.65 * caustic) * c2

        rgb = self._gaussian_blur_bchw(rgb, kernel_size=3, sigma=1.0)
        return torch.clamp(rgb, 0.0, 1.0)

    def generate_background_batch_torch(
        self,
        batch_size,
        bg_mode=None,
        subtle_noise_prob=0.50,
        grayscale_prob=None,
        channels_last_bhwc=True,
    ):
        """Generate a background batch as a GPU tensor, skipping CPU/NumPy transfer when unneeded."""
        b = int(batch_size)
        ps = self.patch_size
        g_prob = self.grayscale_prob if grayscale_prob is None else float(grayscale_prob)

        if bg_mode is not None:
            rgb_bchw = self._render_bg_mode_batch(b, bg_mode)
        else:
            mode_ids = torch.multinomial(self._probs_torch, num_samples=b, replacement=True)
            # Group identical modes contiguously via sort() to avoid iterating over all modes.
            sorted_modes, sorted_idx = torch.sort(mode_ids)
            unique_modes, counts = torch.unique_consecutive(sorted_modes, return_counts=True)

            sorted_rgb = torch.empty((b, 3, ps, ps), dtype=torch.float32, device=self.device)
            offset = 0
            for m_tensor, cnt_tensor in zip(unique_modes, counts):
                cnt = int(cnt_tensor.item())
                m_name = self._modes[int(m_tensor.item())]
                sorted_rgb[offset : offset + cnt] = self._render_bg_mode_batch(cnt, m_name)
                offset += cnt

            rgb_bchw = torch.empty_like(sorted_rgb)
            rgb_bchw[sorted_idx] = sorted_rgb

        noise_mask = torch.rand((b, 1, 1, 1), device=self.device) < subtle_noise_prob
        if noise_mask.any():
            sigma = torch.rand((b, 1, 1, 1), device=self.device) * 0.03 + 0.01
            noise = self._gaussian_blur_bchw(torch.randn_like(rgb_bchw) * sigma, kernel_size=3, sigma=0.75)
            rgb_bchw = torch.where(noise_mask, rgb_bchw + noise, rgb_bchw)

        rgb_bchw = self._to_grayscale_variant_batch(rgb_bchw, prob=g_prob)
        out = torch.clamp(rgb_bchw, 0.0, 1.0)
        return out.permute(0, 2, 3, 1) if channels_last_bhwc else out

    def generate_background_batch(
        self,
        batch_size,
        bg_mode=None,
        subtle_noise_prob=0.50,
        grayscale_prob=None,
    ):
        rgb_bhwc = self.generate_background_batch_torch(
            batch_size=batch_size,
            bg_mode=bg_mode,
            subtle_noise_prob=subtle_noise_prob,
            grayscale_prob=grayscale_prob,
            channels_last_bhwc=True,
        )
        return rgb_bhwc.detach().cpu().numpy().astype(np.float32)

    def generate_background_image(
        self,
        bg_mode=None,
        subtle_noise_prob=0.50,
        grayscale_prob=None,
    ):
        return self.generate_background_batch(
            batch_size=1,
            bg_mode=bg_mode,
            subtle_noise_prob=subtle_noise_prob,
            grayscale_prob=grayscale_prob,
        )[0]

    def _pool_cache_path(self, pool_size):
        pool_dir = os.path.join(self.cache_dir, f"ps{self.patch_size}_pools")
        os.makedirs(pool_dir, exist_ok=True)
        return os.path.join(pool_dir, f"bg_pool_n{pool_size}.npz")

    def save_samples_grid(self, bg_rgb_pool, filename="bg_samples_grid.png", n_show=10):
        os.makedirs(self.preview_dir, exist_ok=True)
        out_path = os.path.join(self.preview_dir, filename)

        count = min(int(n_show), len(bg_rgb_pool))
        indices = np.random.choice(len(bg_rgb_pool), size=count, replace=False) if len(bg_rgb_pool) > 0 else []

        fig, axes = plt.subplots(1, max(1, count), figsize=(2.2 * max(1, count), 2.5))
        if count == 1:
            axes = [axes]

        for i, idx in enumerate(indices):
            ax = axes[i]
            patch = np.clip(bg_rgb_pool[idx], 0.0, 1.0)
            ax.imshow(cv2.resize(patch, (128, 128), interpolation=cv2.INTER_NEAREST))
            ax.set_title(f"bg #{i + 1}", fontsize=8, fontweight="bold")
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out_path

    def get_or_create_pool(
        self,
        pool_size=5000,
        force_regenerate=False,
        log_func=print,
        save_preview=True,
        batch_size=2048,
    ):
        cache_path = self._pool_cache_path(pool_size)
        cache_hit = (not force_regenerate) and os.path.exists(cache_path)
        if cache_hit:
            with np.load(cache_path) as data:
                pool = data["rgb"].astype(np.float32)
            log_func(f"[BG POOL CACHE HIT] Loaded {len(pool):,} backgrounds from {cache_path}")
        else:
            ps = self.patch_size
            pool_tensor = torch.empty((pool_size, ps, ps, 3), dtype=torch.float32, device="cpu")
            bs = max(1, int(batch_size))
            with tqdm(total=pool_size, desc="Pool [bg]", leave=False) as pbar:
                for start in range(0, pool_size, bs):
                    cur_b = min(bs, pool_size - start)
                    batch_gpu = self.generate_background_batch_torch(
                        batch_size=cur_b,
                        channels_last_bhwc=True,
                    )
                    pool_tensor[start : start + cur_b] = batch_gpu.to("cpu", non_blocking=False)
                    pbar.update(cur_b)
            pool = pool_tensor.numpy()
            np.savez(cache_path, rgb=pool)
            log_func(f"[BG POOL CACHE SAVE] Saved {pool_size:,} backgrounds to {cache_path}")

        if save_preview and not cache_hit:
            grid_path = self.save_samples_grid(pool, filename="bg_samples_grid.png", n_show=10)
            log_func(f"[PREVIEW] Saved background sample grid (10) to {os.path.abspath(grid_path)}")

        return pool

    def _gen_neg_bg_only(self, bg_pool=None):
        if bg_pool is not None and len(bg_pool) > 0:
            rgb = bg_pool[int(np.random.randint(0, len(bg_pool)))]
            hsv = self.rgb01_to_hsv01(rgb)
        else:
            rgb_gpu = self.generate_background_batch_torch(
                batch_size=1,
                channels_last_bhwc=False,
            )
            hsv = self.batch_rgb01_to_hsv01_torch(rgb_gpu)[0].detach().cpu().numpy().astype(np.float32)
        return hsv, np.zeros((self.patch_size, self.patch_size), dtype=np.float32)