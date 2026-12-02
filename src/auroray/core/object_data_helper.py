import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


class ObjectDataHelper:
    """Fast GPU-batched helper for generating auroray synthetic scenes with
    configurable patch size (default 16x16) frontmost visible boundary labels
    (1 = visible boundary in center 10x10, 0 = non-boundary), center 10x10
    boundary positivity rule, and pure-bg / small-object scenes.
    """

    POSITIVE_SUBPATTERNS = [
        "auroray_pos_visible_shell",
    ]

    NEGATIVE_SUBPATTERNS = [
        "auroray_neg_no_visible_shell",
        "neg_panel_wall",
        "neg_plain_wall",
        "neg_subtle_texture_wall",
        "neg_bookshelf_dense",
        "neg_grid_floor",
    ]

    POSITIVE_WEIGHTS = {
        "auroray_pos_visible_shell": 1.0,
    }

    NEGATIVE_WEIGHTS = {
        "auroray_neg_no_visible_shell": 1.0,
        "neg_panel_wall": 2.8,
        "neg_plain_wall": 3.0,
        "neg_subtle_texture_wall": 2.5,
        "neg_bookshelf_dense": 2.5,
        "neg_grid_floor": 2.0,
    }

    SHAPES = [
        "circle",
        "ellipse",
        "square",
        "rectangle",
        "diamond",
        "triangle",
        "zigzag",
        "convex_poly",
        "concave_star",
        "organic_blob",
        "elongated",
        "fur_coat",
        "bear_fur",
    ]

    OBJECT_STYLES = [
        "solid",
        "checker",
        "gradient",
        "gloss",
        "mottled",
        "geom_pattern",
        "zebra_stripe",
        "cheetah_spots",
        "fur_texture",
        "slash_fur",
        "perlin_fbm",
        "bark_grain",
        "rock_strata",
        "foliage_tuft",
    ]

    DUST_SIZES = [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
    ]

    def __init__(
        self,
        patch_size=16,
        stride=10,
        center_box_size=10,
        cache_dir="./space/cache/v1_filter",
        preview_dir="./space/model",
        shell_half_width=0.95,
        shell_hw_range=(0.50, 1.80),
        randomize_shell_width=True,
        lighting_prob=0.70,
        camouflage_prob=0.35,
        near_bg_spread=0.28,
        obj_diam_range=(3.0, 64.0),
        target_diam_range=(20.0, 64.0),
        num_objects_range=(0, 3),
        num_target_range=(0, 1),
        num_dust_range=(0, 12),
        zero_intervening_prob=0.50,
        grayscale_prob=0.45,
        device=None,
    ):
        self.patch_size = int(patch_size)
        self.stride = max(1, int(stride))
        self.center_box_size = max(1, min(int(center_box_size), self.patch_size))
        self.center = self.patch_size // 2
        self.cache_dir = cache_dir
        self.preview_dir = preview_dir
        self.shell_half_width = float(shell_half_width)
        self.shell_hw_range = (float(shell_hw_range[0]), float(shell_hw_range[1]))
        self.randomize_shell_width = bool(randomize_shell_width)
        self.lighting_prob = float(np.clip(lighting_prob, 0.0, 1.0))
        self.camouflage_prob = float(np.clip(camouflage_prob, 0.0, 1.0))
        self.near_bg_spread = float(near_bg_spread)
        self.obj_diam_range = (float(obj_diam_range[0]), float(obj_diam_range[1]))
        self.target_diam_range = (float(target_diam_range[0]), float(target_diam_range[1]))
        self.num_objects_range = (int(num_objects_range[0]), int(num_objects_range[1]))
        self.num_target_range = (int(num_target_range[0]), int(num_target_range[1]))
        self.num_dust_range = (int(num_dust_range[0]), int(num_dust_range[1]))
        self.zero_intervening_prob = float(np.clip(zero_intervening_prob, 0.0, 0.95))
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

        y0, y1, x0, x1 = self.get_center_box_bounds(ps, ps, box_size=self.center_box_size)
        c_mask = torch.zeros((ps, ps), dtype=torch.bool, device=self.device)
        c_mask[y0:y1, x0:x1] = True
        self.register_center_mask = c_mask

        self.pattern_registry = {
            "auroray_pos_visible_shell": self._gen_pos_visible_shell,
            "auroray_neg_no_visible_shell": self._gen_neg_no_visible_shell,
            "neg_panel_wall": self._gen_neg_panel_wall,
            "neg_plain_wall": self._gen_neg_plain_wall,
            "neg_subtle_texture_wall": self._gen_neg_subtle_texture_wall,
            "neg_bookshelf_dense": self._gen_neg_bookshelf_dense,
            "neg_grid_floor": self._gen_neg_grid_floor,
        }

    @staticmethod
    def get_center_box_bounds(h, w, box_size=10):
        bs = max(1, min(int(box_size), h, w))
        y0 = (h - bs) // 2
        x0 = (w - bs) // 2
        return y0, y0 + bs, x0, x0 + bs

    @classmethod
    def has_center_10x10_boundary_batch(cls, shell_mask_bchw_or_bhw, box_size=10, thresh=0.5):
        m = shell_mask_bchw_or_bhw
        if m.ndim == 4:
            m = m.squeeze(1)
        _, h, w = m.shape
        y0, y1, x0, x1 = cls.get_center_box_bounds(h, w, box_size=box_size)
        c10 = m[:, y0:y1, x0:x1]
        if torch.is_tensor(c10):
            return (c10 > thresh).any(dim=(1, 2))
        return np.any(c10 > thresh, axis=(1, 2))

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
        key = (int(kernel_size), float(sigma), str(dtype), str(device))
        cached = self._gauss_kernel_cache.get(key)
        if cached is not None:
            return cached
        radius = int(kernel_size) // 2
        coords = torch.arange(-radius, radius + 1, dtype=dtype, device=device)
        g1d = torch.exp(-(coords ** 2) / (2.0 * (float(sigma) ** 2)))
        g1d = g1d / g1d.sum()
        k2d = (g1d[:, None] * g1d[None, :]).view(1, 1, int(kernel_size), int(kernel_size))
        self._gauss_kernel_cache[key] = k2d
        return k2d

    def _gaussian_blur_bchw(self, x, kernel_size=3, sigma=0.7):
        radius = kernel_size // 2
        k2d = self._get_gaussian_kernel_2d(kernel_size, sigma, x.dtype, x.device)
        c = x.shape[1]
        weight = k2d.expand(c, 1, kernel_size, kernel_size)
        padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
        return F.conv2d(padded, weight, groups=c)

    def _fbm_2d_batch(self, batch_size, base_res_list=(2, 4, 8), weights=(0.55, 0.30, 0.15)):
        """Generate multi-octave smooth noise (Perlin/fBm-like) on GPU normalized to [0, 1]."""
        b = int(batch_size)
        ps = self.patch_size
        acc = torch.zeros((b, 1, ps, ps), dtype=torch.float32, device=self.device)
        w_sum = 0.0
        for res, w in zip(base_res_list, weights):
            r = max(2, int(res))
            grid = torch.rand((b, 1, r, r), dtype=torch.float32, device=self.device)
            up = F.interpolate(grid, size=(ps, ps), mode="bilinear", align_corners=False)
            acc = acc + float(w) * up
            w_sum += float(w)
        acc = acc / max(w_sum, 1e-6)
        lo = acc.amin(dim=(2, 3), keepdim=True)
        hi = acc.amax(dim=(2, 3), keepdim=True)
        return torch.clamp((acc - lo) / torch.clamp(hi - lo, min=1e-5), 0.0, 1.0)[:, 0]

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

        g_scale = torch.rand((b, 1, 1, 1), device=self.device) * 0.50 + 0.90
        g_shift = (torch.rand((b, 1, 1, 1), device=self.device) - 0.5) * 0.12
        gray_enh = torch.clamp((gray - 0.5) * g_scale + 0.5 + g_shift, 0.02, 0.98)

        soft_mask = torch.rand((b, 1, 1, 1), device=self.device) < 0.15
        gray_mixed = torch.where(soft_mask, rgb_bchw * 0.10 + gray_enh * 0.90, gray_enh)
        return torch.clamp(torch.where(apply_mask, gray_mixed, rgb_bchw), 0.0, 1.0)

    def _rand_color_batch(self, batch_size, low=0.05, high=0.95):
        return torch.rand((batch_size, 3, 1, 1), dtype=torch.float32, device=self.device) * (high - low) + low

    def _contrasting_color_batch(self, base_col, min_diff=0.22):
        b = base_col.shape[0]
        cand = self._rand_color_batch(b, 0.05, 0.95)
        dist = torch.norm(cand - base_col, dim=1, keepdim=True)
        need_shift = dist < min_diff
        shifted = torch.clamp(
            torch.where(base_col > 0.5, base_col - min_diff, base_col + min_diff),
            0.04,
            0.96,
        )
        return torch.where(need_shift, shifted, cand)

    def _shape_distance_field_batch(self, shape_ids, obj_cy, obj_cx, rot_angle, radius, fur_jitter=None):
        b = obj_cy.shape[0]
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)

        cy = obj_cy.view(b, 1, 1)
        cx = obj_cx.view(b, 1, 1)
        r = torch.clamp(radius, min=1.0).view(b, 1, 1)

        dx = xx - cx
        dy = yy - cy
        cos_r = torch.cos(rot_angle).view(b, 1, 1)
        sin_r = torch.sin(rot_angle).view(b, 1, 1)
        u = dx * cos_r + dy * sin_r
        v = -dx * sin_r + dy * cos_r

        aspect = torch.rand((b, 1, 1), device=self.device) * 0.95 + 1.30
        diam_aspect = torch.clamp(torch.rand((b, 1, 1), device=self.device) * 0.70 + 0.68, min=0.5)
        h_factor = torch.rand((b, 1, 1), device=self.device) * 0.55 + 0.78
        teeth = torch.randint(5, 11, (b, 1, 1), device=self.device, dtype=torch.float32)
        zig_amp = torch.minimum(r * 0.35, torch.rand((b, 1, 1), device=self.device) * 1.4 + 0.8)

        d_circle = torch.sqrt(u ** 2 + v ** 2)
        d_ellipse = torch.sqrt((u / aspect) ** 2 + (v * aspect) ** 2)
        d_square = torch.maximum(torch.abs(u), torch.abs(v))
        d_rect = torch.maximum(torch.abs(u) / aspect, torch.abs(v) * aspect)
        d_diamond = torch.abs(u) * diam_aspect + torch.abs(v) / diam_aspect
        m1 = (-u - r * 0.45) * 1.15 * h_factor
        m2 = 0.5 * u * h_factor + 0.866 * torch.abs(v) - r * 0.65
        d_tri = torch.maximum(m1, m2) + r
        ang = torch.atan2(v, u)
        zig = (2.0 * torch.abs(((ang * teeth / (2.0 * torch.pi)) % 1.0) - 0.5) - 0.5) * zig_amp
        d_zig = d_circle + zig

        n_verts = 6
        vert_angles = torch.sort(
            torch.rand((b, n_verts, 1, 1), device=self.device) * (2.0 * torch.pi), dim=1
        ).values
        vert_radii = r.unsqueeze(1) * (torch.rand((b, n_verts, 1, 1), device=self.device) * 0.42 + 0.68)
        vx = torch.cos(vert_angles) * vert_radii
        vy = torch.sin(vert_angles) * vert_radii
        vx_next = torch.roll(vx, shifts=-1, dims=1)
        vy_next = torch.roll(vy, shifts=-1, dims=1)
        edge_dx = vx_next - vx
        edge_dy = vy_next - vy
        edge_len = torch.sqrt(edge_dx ** 2 + edge_dy ** 2) + 1e-6
        nx_e = edge_dy / edge_len
        ny_e = -edge_dx / edge_len
        signed_hp = (u.unsqueeze(1) - vx) * nx_e + (v.unsqueeze(1) - vy) * ny_e
        d_convex = signed_hp.amax(dim=1) + r

        conc_lobes = torch.randint(3, 7, (b, 1, 1), device=self.device, dtype=torch.float32)
        conc_phase1 = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        conc_phase2 = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        conc_depth = r * (torch.rand((b, 1, 1), device=self.device) * 0.26 + 0.24)
        conc_mod = (
            0.65 * torch.cos(ang * conc_lobes + conc_phase1)
            + 0.35 * torch.abs(torch.sin(ang * (conc_lobes * 0.5) + conc_phase2))
        ) * conc_depth
        d_concave = d_circle + conc_mod

        p_a = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        p_b = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        p_c = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        org_amp = r * (torch.rand((b, 1, 1), device=self.device) * 0.18 + 0.14)
        org_mod = (
            0.50 * torch.sin(ang * 2.0 + p_a)
            + 0.30 * torch.cos(ang * 3.0 + p_b)
            + 0.20 * torch.sin(ang * 5.0 + p_c)
        ) * org_amp
        d_organic = torch.sqrt((u / 1.15) ** 2 + (v * 1.15) ** 2) + org_mod

        elong_aspect = torch.rand((b, 1, 1), device=self.device) * 3.5 + 3.2
        bend = torch.sin(u / torch.clamp(r * 0.8, min=1.2)) * (torch.rand((b, 1, 1), device=self.device) * 1.4)
        d_elong = torch.sqrt((u / elong_aspect) ** 2 + ((v - bend) * 1.25) ** 2)

        fur_coat_lobes = torch.randint(10, 22, (b, 1, 1), device=self.device, dtype=torch.float32)
        fur_coat_phase = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        fur_coat_amp = torch.minimum(r * 0.28, torch.rand((b, 1, 1), device=self.device) * 1.4 + 0.9)
        tuft_wave = torch.abs(torch.sin(ang * fur_coat_lobes * 0.5 + fur_coat_phase))
        d_fur_coat = d_circle - (tuft_wave - 0.35) * fur_coat_amp

        # Bear fur silhouette: drooping fur tufts along a slightly oval/rounded body
        bear_lobes = torch.randint(12, 24, (b, 1, 1), device=self.device, dtype=torch.float32)
        bear_phase = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        bear_tuft_amp = torch.minimum(r * 0.30, torch.rand((b, 1, 1), device=self.device) * 1.5 + 0.8)
        droop_bias = torch.clamp(dy / torch.clamp(r, min=1.0), -1.0, 1.0) * (r * 0.14)
        bear_tufts = torch.pow(torch.abs(torch.sin(ang * bear_lobes * 0.5 + bear_phase)), 1.4)
        d_bear_fur = torch.sqrt((u / 1.12) ** 2 + (v * 0.94) ** 2) - (bear_tufts - 0.30) * bear_tuft_amp - droop_bias

        candidates = torch.stack(
            [
                d_circle,
                d_ellipse,
                d_square,
                d_rect,
                d_diamond,
                d_tri,
                d_zig,
                d_convex,
                d_concave,
                d_organic,
                d_elong,
                d_fur_coat,
                d_bear_fur,
            ],
            dim=0,
        )
        idx = shape_ids.view(1, b, 1, 1).expand(1, b, self.patch_size, self.patch_size)
        metric = torch.gather(candidates, 0, idx).squeeze(0)

        if fur_jitter is not None:
            fur_mask = fur_jitter.view(b, 1, 1) > 0.0
            if fur_mask.any():
                n_raw = torch.randn((b, 1, self.patch_size, self.patch_size), device=self.device)
                n_sm = self._gaussian_blur_bchw(n_raw, kernel_size=3, sigma=0.55)[:, 0]
                metric = torch.where(fur_mask, metric + n_sm * fur_jitter.view(b, 1, 1), metric)

        return metric

    def _render_bear_fur_texture_batch(self, signed_dist, radius, obj_cy, obj_cx, base_ref_rgb=None):
        """Render brown bear fur with drooping/slightly wavy fur strands and subtle
        warm brown / dark brown / ochre tone variations across interior and perimeter.
        """
        b = signed_dist.shape[0]
        ps = self.patch_size
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)
        cy = obj_cy.view(b, 1, 1)
        cx = obj_cx.view(b, 1, 1)
        r = torch.clamp(radius.view(b, 1, 1), min=1.0)

        # Bear fur palette: warm ochre-brown, rich chestnut, and deep umber
        pal_warm = torch.tensor([0.46, 0.31, 0.16], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        pal_mid = torch.tensor([0.34, 0.22, 0.12], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        pal_dark = torch.tensor([0.21, 0.14, 0.08], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        tone_pick = torch.randint(0, 3, (b, 1, 1, 1), device=self.device)
        base_bear = torch.where(tone_pick == 0, pal_warm, torch.where(tone_pick == 1, pal_mid, pal_dark))
        base_bear = torch.clamp(
            base_bear + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.08,
            0.04,
            0.85,
        )

        if base_ref_rgb is not None:
            is_camo = (torch.rand((b, 1, 1, 1), device=self.device) < (self.camouflage_prob * 0.5)).float()
            bg_mean = base_ref_rgb.mean(dim=(2, 3), keepdim=True)
            blended_base = torch.clamp(0.75 * base_bear + 0.25 * bg_mean, 0.04, 0.88)
            c_main = is_camo * blended_base + (1.0 - is_camo) * base_bear
        else:
            c_main = base_bear

        # Fur strands hang mostly downward (+y) with slight tilt and gentle wave
        tilt = (torch.rand((b, 1, 1), device=self.device) - 0.5) * 0.45
        ang_rad = (0.5 * torch.pi) + tilt
        along = (xx - cx) * torch.cos(ang_rad) + (yy - cy) * torch.sin(ang_rad)
        across = -(xx - cx) * torch.sin(ang_rad) + (yy - cy) * torch.cos(ang_rad)

        wave = torch.sin(along * 0.55 + torch.sin(across * 1.3) * 0.9) * 0.75
        freq1 = torch.rand((b, 1, 1), device=self.device) * 2.0 + 3.2
        freq2 = freq1 * 2.1
        s1 = 0.5 + 0.5 * torch.sin((across + wave) * freq1)
        s2 = 0.5 + 0.5 * torch.sin((across * 1.7 - wave * 0.6) * freq2 + 1.1)

        fbm = self._fbm_2d_batch(b, base_res_list=(2, 4, 8), weights=(0.45, 0.35, 0.20)).unsqueeze(1)
        fine_h = torch.rand((b, 1, ps, ps), device=self.device)
        fine_h = self._gaussian_blur_bchw(fine_h, kernel_size=3, sigma=0.45)

        strand_map = torch.clamp(
            0.45 * s1.unsqueeze(1) + 0.25 * s2.unsqueeze(1) + 0.20 * fbm + 0.10 * fine_h,
            0.0,
            1.0,
        )

        # Subtle color shift between interior and perimeter (or nearly same tone)
        sub_shift = (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.08
        c_peri = torch.clamp(c_main + sub_shift, 0.04, 0.88)

        lo_main = torch.clamp(c_main * 0.62, 0.02, 0.75)
        hi_main = torch.clamp(c_main * 1.35 + 0.04, 0.08, 0.95)
        tex_main = (1.0 - strand_map) * lo_main + strand_map * hi_main

        lo_peri = torch.clamp(c_peri * 0.65, 0.02, 0.75)
        hi_peri = torch.clamp(c_peri * 1.32 + 0.03, 0.08, 0.95)
        tex_peri = (1.0 - strand_map) * lo_peri + strand_map * hi_peri

        peri_w = torch.clamp(
            1.0 - torch.clamp(signed_dist, min=0.0) / torch.clamp(r * 0.40, min=1.2),
            0.0,
            1.0,
        ).unsqueeze(1)
        return torch.clamp((1.0 - peri_w) * tex_main + peri_w * tex_peri, 0.0, 1.0)

    def _render_fur_coat_texture_batch(self, signed_dist, radius, obj_cy, obj_cx, base_ref_rgb=None):
        """Render an object whose interior and fur-like perimeter both have fur strands,
        with identical or subtly shifted colors between perimeter and interior.
        """
        b = signed_dist.shape[0]
        ps = self.patch_size
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)
        cy = obj_cy.view(b, 1, 1)
        cx = obj_cx.view(b, 1, 1)
        r = torch.clamp(radius.view(b, 1, 1), min=1.0)

        if base_ref_rgb is not None:
            bg_mean = base_ref_rgb.mean(dim=(2, 3), keepdim=True)
            cy_idx = torch.clamp(torch.round(obj_cy).long(), 0, ps - 1)
            cx_idx = torch.clamp(torch.round(obj_cx).long(), 0, ps - 1)
            b_idx = torch.arange(b, device=self.device)
            local_col = base_ref_rgb[b_idx, :, cy_idx, cx_idx].view(b, 3, 1, 1)
            use_local = (torch.rand((b, 1, 1, 1), device=self.device) < 0.5).float()
            anchor_col = use_local * local_col + (1.0 - use_local) * bg_mean
            is_camo = (torch.rand((b, 1, 1, 1), device=self.device) < self.camouflage_prob).float()
            near_bg = torch.clamp(
                anchor_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.12,
                0.05,
                0.95,
            )
            c_base = is_camo * near_bg + (1.0 - is_camo) * self._rand_color_batch(b, 0.08, 0.92)
        else:
            c_base = self._rand_color_batch(b, 0.08, 0.92)

        fur_dir = (torch.rand((b, 1, 1), device=self.device) - 0.5) * 1.4 - (0.35 * torch.pi)
        ang_from_center = torch.atan2(yy - cy, xx - cx)
        local_dir = 0.75 * fur_dir + 0.25 * ang_from_center

        u = (xx - cx) * torch.cos(local_dir) + (yy - cy) * torch.sin(local_dir)
        v = -(xx - cx) * torch.sin(local_dir) + (yy - cy) * torch.cos(local_dir)

        strand_freq = torch.rand((b, 1, 1), device=self.device) * 2.2 + 2.6
        wave_along = torch.sin(u * 0.65 + torch.sin(v * 1.4) * 0.8) * 0.6
        strands = 0.5 + 0.5 * torch.sin((v + wave_along) * strand_freq)

        fine_noise = torch.rand((b, 1, ps, ps), device=self.device)
        fine_blur = self._gaussian_blur_bchw(fine_noise, kernel_size=3, sigma=0.5)[:, 0]
        fur_pattern = torch.clamp(0.70 * strands + 0.30 * fine_blur, 0.0, 1.0).unsqueeze(1)

        same_tone = (torch.rand((b, 1, 1, 1), device=self.device) < 0.30).float()
        subtle_delta = (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.12 * (1.0 - same_tone)
        c_inner = torch.clamp(c_base + subtle_delta * 0.5, 0.04, 0.96)
        c_outer = torch.clamp(c_base - subtle_delta * 0.5, 0.04, 0.96)

        inner_lo = torch.clamp(c_inner - 0.09, 0.02, 0.92)
        inner_hi = torch.clamp(c_inner + 0.09, 0.06, 0.98)
        inner_rgb = (1.0 - fur_pattern) * inner_lo + fur_pattern * inner_hi

        outer_lo = torch.clamp(c_outer - 0.09, 0.02, 0.92)
        outer_hi = torch.clamp(c_outer + 0.09, 0.06, 0.98)
        outer_rgb = (1.0 - fur_pattern) * outer_lo + fur_pattern * outer_hi

        perim_weight = torch.clamp(
            1.0 - torch.clamp(signed_dist, min=0.0) / torch.clamp(r * 0.45, min=1.5),
            0.0,
            1.0,
        ).unsqueeze(1)
        return torch.clamp((1.0 - perim_weight) * inner_rgb + perim_weight * outer_rgb, 0.0, 1.0)

    def _render_object_texture_batch(self, style_ids, signed_dist, radius, obj_cy, obj_cx, base_ref_rgb=None):
        b = signed_dist.shape[0]
        ps = float(self.patch_size)
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)
        cy = obj_cy.view(b, 1, 1)
        cx = obj_cx.view(b, 1, 1)
        r = radius.view(b, 1, 1)

        if base_ref_rgb is not None:
            bg_mean = base_ref_rgb.mean(dim=(2, 3), keepdim=True)
            cy_idx = torch.clamp(torch.round(obj_cy).long(), 0, self.patch_size - 1)
            cx_idx = torch.clamp(torch.round(obj_cx).long(), 0, self.patch_size - 1)
            b_idx = torch.arange(b, device=self.device)
            local_col = base_ref_rgb[b_idx, :, cy_idx, cx_idx].view(b, 3, 1, 1)
            use_local = (torch.rand((b, 1, 1, 1), device=self.device) < 0.5).float()
            anchor_col = use_local * local_col + (1.0 - use_local) * bg_mean

            is_camo = (torch.rand((b, 1, 1, 1), device=self.device) < self.camouflage_prob).float()
            is_ultra_blend = (torch.rand((b, 1, 1, 1), device=self.device) < 0.35).float()
            spread = torch.where(
                is_ultra_blend > 0.5,
                torch.rand((b, 1, 1, 1), device=self.device) * 0.06 + 0.01,
                torch.rand((b, 1, 1, 1), device=self.device) * self.near_bg_spread + 0.03,
            )
            near_bg = torch.clamp(
                anchor_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * (2.0 * spread),
                0.03,
                0.97,
            )
            rand_c1 = self._rand_color_batch(b, 0.06, 0.94)
            c1 = is_camo * near_bg + (1.0 - is_camo) * rand_c1

            camo_c2 = torch.clamp(
                anchor_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * (2.0 * spread * 1.4),
                0.03,
                0.97,
            )
            contrast_c2 = self._contrasting_color_batch(c1, min_diff=0.20)
            c2 = is_camo * camo_c2 + (1.0 - is_camo) * contrast_c2
        else:
            c1 = self._rand_color_batch(b, 0.06, 0.94)
            c2 = self._contrasting_color_batch(c1, min_diff=0.20)

        ang = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
        fx = torch.rand((b, 1, 1), device=self.device) * 1.4 + 0.7
        fy = torch.rand((b, 1, 1), device=self.device) * 1.4 + 0.7
        band_pos = torch.rand((b, 1, 1), device=self.device) * 0.8 - 0.4
        pat_type = torch.randint(0, 3, (b, 1, 1, 1), device=self.device)

        mottle_noise = torch.rand((b, 1, self.patch_size, self.patch_size), device=self.device)
        mottle_blur = self._gaussian_blur_bchw(mottle_noise, kernel_size=3, sigma=0.7)[:, 0]
        mottle_m = torch.clamp((mottle_blur - 0.44) * 2.8, 0.0, 1.0).unsqueeze(1)

        t_solid = c1.expand(b, 3, self.patch_size, self.patch_size)

        m_chk = ((torch.floor((xx - cx) * fx) + torch.floor((yy - cy) * fy)) % 2 == 0).float().unsqueeze(1)
        t_chk = m_chk * c1 + (1.0 - m_chk) * c2

        denom_g = torch.clamp(torch.minimum(torch.full_like(r, ps), r * 1.5), min=1.5)
        proj_g = ((xx - cx) * torch.cos(ang) + (yy - cy) * torch.sin(ang)) / denom_g
        tg = torch.clamp(0.5 + 0.5 * proj_g, 0.0, 1.0).unsqueeze(1)
        t_grad = (1.0 - tg) * c1 + tg * c2

        denom_gl = torch.clamp(torch.minimum(torch.full_like(r, ps), r * 1.2), min=1.5)
        proj_gl = ((xx - cx) * torch.cos(ang) + (yy - cy) * torch.sin(ang)) / denom_gl
        band = torch.exp(-((proj_gl - band_pos) ** 2) / 0.18).unsqueeze(1)
        hi = torch.clamp(c1 + 0.48, 0.0, 1.0)
        t_gloss = c1 * (1.0 - 0.68 * band) + hi * (0.68 * band)

        t_mottle = (1.0 - mottle_m) * c1 + mottle_m * c2

        ring = (0.5 + 0.5 * torch.sin(torch.clamp(signed_dist, min=0.0) * 2.4)).unsqueeze(1)
        t_ring = ring * c1 + (1.0 - ring) * c2
        coord_s = (xx - cx) * torch.cos(ang) + (yy - cy) * torch.sin(ang)
        stripe = (torch.floor(coord_s * 1.4) % 2 == 0).float().unsqueeze(1)
        t_stripe = stripe * c1 + (1.0 - stripe) * c2
        grid = (((torch.abs(xx - cx) % 2.4 < 0.8) | (torch.abs(yy - cy) % 2.4 < 0.8))).float().unsqueeze(1)
        t_grid = grid * c2 + (1.0 - grid) * c1
        t_geom = torch.where(pat_type == 0, t_ring, torch.where(pat_type == 1, t_stripe, t_grid))

        u_z = (xx - cx) * torch.cos(ang) + (yy - cy) * torch.sin(ang)
        v_z = -(xx - cx) * torch.sin(ang) + (yy - cy) * torch.cos(ang)
        z_freq = torch.rand((b, 1, 1), device=self.device) * 2.2 + 2.2
        z_warp = torch.sin(v_z * 0.9) * 0.9
        z_wave = torch.clamp(0.5 + 0.5 * torch.sin((u_z + z_warp) * z_freq), 0.0, 1.0).unsqueeze(1)
        z_dark = torch.clamp(c1 * 0.25, 0.03, 0.35)
        z_light = torch.clamp(c1 * 0.4 + torch.tensor([0.55, 0.53, 0.48], device=self.device).view(1, 3, 1, 1), 0.2, 0.98)
        t_zebra = (1.0 - z_wave) * z_dark + z_wave * z_light

        ch_base = torch.clamp(
            torch.tensor([0.74, 0.58, 0.28], device=self.device).view(1, 3, 1, 1)
            + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.16,
            0.15,
            0.92,
        )
        ch_spot_col = torch.clamp(ch_base * 0.22, 0.03, 0.28)
        spot_grid_x = ((xx - cx) * 1.45 + torch.sin(yy * 1.2) * 0.7) % 3.2 - 1.6
        spot_grid_y = ((yy - cy) * 1.45 + torch.cos(xx * 1.2) * 0.7) % 3.2 - 1.6
        spot_d = torch.sqrt(spot_grid_x ** 2 + spot_grid_y ** 2)
        spot_m = torch.clamp((1.05 - spot_d) * 2.2, 0.0, 1.0).unsqueeze(1)
        t_cheetah = (1.0 - spot_m) * ch_base + spot_m * ch_spot_col

        fur_ang = (torch.rand((b, 1, 1), device=self.device) - 0.5) * 1.2 - (0.5 * torch.pi)
        fu = (xx - cx) * torch.cos(fur_ang) + (yy - cy) * torch.sin(fur_ang)
        fv = -(xx - cx) * torch.sin(fur_ang) + (yy - cy) * torch.cos(fur_ang)
        fur_wave = 0.5 + 0.5 * torch.sin(fv * 3.6 + torch.sin(fu * 1.5) * 1.4)
        fur_n = torch.rand((b, 1, self.patch_size, self.patch_size), device=self.device)
        fur_mix = torch.clamp(0.65 * fur_wave.unsqueeze(1) + 0.35 * fur_n, 0.0, 1.0)
        fur_hi = torch.clamp(c1 + 0.16, 0.05, 0.95)
        fur_lo = torch.clamp(c1 - 0.16, 0.02, 0.85)
        t_fur = (1.0 - fur_mix) * fur_lo + fur_mix * fur_hi

        slash_ang = torch.rand((b, 1, 1), device=self.device) * 0.55 - 0.85
        su = (xx - cx) * torch.cos(slash_ang) + (yy - cy) * torch.sin(slash_ang)
        sv = -(xx - cx) * torch.sin(slash_ang) + (yy - cy) * torch.cos(slash_ang)
        slash_pitch = torch.rand((b, 1, 1), device=self.device) * 0.8 + 1.4
        slash_phase = ((su + sv * 0.65) / slash_pitch) % 1.0
        slash_line = torch.clamp(1.0 - torch.abs(slash_phase - 0.5) * 3.2, 0.0, 1.0).unsqueeze(1)

        border_v = torch.rand((b, 1, 1), device=self.device) * (ps * 0.35) + (ps * 0.12)
        border_line = torch.clamp(1.0 - torch.abs(sv - border_v) / 0.85, 0.0, 1.0).unsqueeze(1)

        slash_hi = torch.clamp(c1 * 1.18 + 0.10, 0.08, 0.96)
        slash_lo = torch.clamp(c1 * 0.65, 0.03, 0.75)
        border_col = torch.clamp(c1 * 0.25, 0.02, 0.40)

        t_slash_fur = (1.0 - slash_line) * slash_lo + slash_line * slash_hi
        t_slash_fur = (1.0 - border_line) * t_slash_fur + border_line * border_col

        fbm_a = self._fbm_2d_batch(b, base_res_list=(2, 4, 8), weights=(0.50, 0.30, 0.20)).unsqueeze(1)
        fbm_contour = torch.abs(
            torch.sin(fbm_a * (2.0 * torch.pi) * (torch.rand((b, 1, 1, 1), device=self.device) * 2.0 + 1.5))
        )
        t_perlin = (1.0 - fbm_contour) * c1 + fbm_contour * c2

        bark_wave = torch.abs(torch.sin(v_z * 2.4 + fbm_a[:, 0] * 4.5))
        bark_crack = torch.clamp(1.0 - torch.abs(bark_wave * 2.0 - 1.0) * 3.5, 0.0, 1.0).unsqueeze(1)
        bark_dark = torch.clamp(c1 * 0.35, 0.02, 0.45)
        bark_light = torch.clamp(c1 * 1.15 + 0.08, 0.08, 0.96)
        t_bark = (1.0 - bark_crack) * bark_light + bark_crack * bark_dark

        ridge_n = 1.0 - torch.abs(fbm_a * 2.0 - 1.0)
        sharp_ridge = torch.pow(torch.clamp(ridge_n, 0.0, 1.0), 2.2)
        hi_freq = (torch.rand((b, 1, self.patch_size, self.patch_size), device=self.device) - 0.5) * 0.22
        t_rock = torch.clamp((1.0 - sharp_ridge) * c1 + sharp_ridge * c2 + hi_freq, 0.0, 1.0)

        n_blades = 28
        bx0 = torch.rand((b, n_blades, 1, 1), device=self.device) * ps
        by0 = torch.rand((b, n_blades, 1, 1), device=self.device) * ps
        b_ang = ang.unsqueeze(1) + (torch.rand((b, n_blades, 1, 1), device=self.device) - 0.5) * 1.2
        b_len = torch.rand((b, n_blades, 1, 1), device=self.device) * (ps * 0.35) + 1.5
        b_hw = torch.rand((b, n_blades, 1, 1), device=self.device) * 0.25 + 0.20
        bdx = torch.cos(b_ang) * b_len
        bdy = torch.sin(b_ang) * b_len
        blen2 = torch.clamp(bdx ** 2 + bdy ** 2, min=1e-4)
        bpx = xx.unsqueeze(1) - bx0
        bpy = yy.unsqueeze(1) - by0
        bt = torch.clamp((bpx * bdx + bpy * bdy) / blen2, 0.0, 1.0)
        b_dist = torch.sqrt((xx.unsqueeze(1) - (bx0 + bt * bdx)) ** 2 + (yy.unsqueeze(1) - (by0 + bt * bdy)) ** 2)
        b_w = torch.clamp(1.0 - b_dist / (b_hw + 0.25), 0.0, 1.0)
        b_sum = b_w.sum(dim=1, keepdim=True)
        b_norm = torch.where(b_sum > 1e-6, b_w / torch.clamp(b_sum, min=1e-6), b_w)
        b_cols = torch.where(
            (torch.arange(n_blades, device=self.device).view(1, n_blades, 1, 1, 1) % 2) == 0,
            c1.unsqueeze(1),
            c2.unsqueeze(1),
        )
        b_fg = (b_norm.unsqueeze(2) * b_cols).sum(dim=1)
        b_blend = torch.clamp(b_sum, 0.0, 1.0)
        t_foliage = c1 * (1.0 - b_blend) + b_fg * b_blend

        styles_all = torch.stack(
            [
                t_solid,
                t_chk,
                t_grad,
                t_gloss,
                t_mottle,
                t_geom,
                t_zebra,
                t_cheetah,
                t_fur,
                t_slash_fur,
                t_perlin,
                t_bark,
                t_rock,
                t_foliage,
            ],
            dim=0,
        )
        s_idx = style_ids.view(1, b, 1, 1, 1).expand(1, b, 3, self.patch_size, self.patch_size)
        return torch.clamp(torch.gather(styles_all, 0, s_idx).squeeze(0), 0.0, 1.0)

    def _generate_object_batch(
        self,
        batch_size,
        diam_range,
        placement_mode="random",
        base_ref_rgb=None,
    ):
        b = int(batch_size)
        ps = self.patch_size
        c = float(self.center)

        shape_ids = torch.randint(0, len(self.SHAPES), (b,), device=self.device)
        style_ids = torch.randint(0, len(self.OBJECT_STYLES), (b,), device=self.device)

        diameters = torch.rand((b,), device=self.device) * (diam_range[1] - diam_range[0]) + diam_range[0]
        radius = torch.clamp(diameters * 0.5, min=1.5)

        if placement_mode == "intersect_patch":
            y0, y1, x0, x1 = self.get_center_box_bounds(ps, ps, box_size=self.center_box_size)
            span_x = float(max(1, x1 - x0 - 1))
            span_y = float(max(1, y1 - y0 - 1))
            px = torch.rand((b,), device=self.device) * span_x + float(x0)
            py = torch.rand((b,), device=self.device) * span_y + float(y0)
            ang = torch.rand((b,), device=self.device) * (2.0 * torch.pi)
            r_off = radius + (torch.rand((b,), device=self.device) * 0.6 - 0.3)
            obj_cx = px + r_off * torch.cos(ang)
            obj_cy = py + r_off * torch.sin(ang)
        elif placement_mode == "cover_patch_interior":
            radius = torch.maximum(radius, torch.full_like(radius, float(ps) * 1.4))
            obj_cx = c + (torch.rand((b,), device=self.device) * 2.0 - 1.0)
            obj_cy = c + (torch.rand((b,), device=self.device) * 2.0 - 1.0)
        elif placement_mode == "outside_patch":
            ang = torch.rand((b,), device=self.device) * (2.0 * torch.pi)
            dist = radius + float(ps) + 5.0 + torch.rand((b,), device=self.device) * 6.0
            obj_cx = c + dist * torch.cos(ang)
            obj_cy = c + dist * torch.sin(ang)
        else:
            margin = torch.minimum(radius * 0.95, torch.full_like(radius, ps * 1.4))
            obj_cx = (torch.rand((b,), device=self.device) * 2.0 - 1.0) * margin + (ps - 1.0) * 0.5
            obj_cy = (torch.rand((b,), device=self.device) * 2.0 - 1.0) * margin + (ps - 1.0) * 0.5

        rot_angle = torch.rand((b,), device=self.device) * (2.0 * torch.pi)
        has_fur_border = torch.rand((b,), device=self.device) < 0.35
        fur_jitter = torch.where(
            has_fur_border,
            torch.rand((b,), device=self.device) * 0.55 + 0.15,
            torch.zeros((b,), device=self.device),
        )

        metric = self._shape_distance_field_batch(
            shape_ids, obj_cy, obj_cx, rot_angle, radius, fur_jitter=fur_jitter
        )
        signed_dist = radius.view(b, 1, 1) - metric
        mask = signed_dist >= 0.0

        if self.randomize_shell_width:
            lo_hw, hi_hw = self.shell_hw_range
            shell_hw = torch.rand((b, 1, 1), device=self.device) * (hi_hw - lo_hw) + lo_hw
        else:
            shell_hw = torch.full((b, 1, 1), self.shell_half_width, device=self.device)
        shell_mask = torch.abs(signed_dist) <= shell_hw

        rgb = self._render_object_texture_batch(
            style_ids, signed_dist, radius, obj_cy, obj_cx, base_ref_rgb=base_ref_rgb
        )

        fur_coat_id = self.SHAPES.index("fur_coat")
        is_fur_coat = shape_ids == fur_coat_id
        if is_fur_coat.any():
            fur_rgb = self._render_fur_coat_texture_batch(
                signed_dist, radius, obj_cy, obj_cx, base_ref_rgb=base_ref_rgb
            )
            rgb = torch.where(is_fur_coat.view(b, 1, 1, 1), fur_rgb, rgb)

        bear_fur_id = self.SHAPES.index("bear_fur")
        is_bear_fur = shape_ids == bear_fur_id
        if is_bear_fur.any():
            bear_rgb = self._render_bear_fur_texture_batch(
                signed_dist, radius, obj_cy, obj_cx, base_ref_rgb=base_ref_rgb
            )
            rgb = torch.where(is_bear_fur.view(b, 1, 1, 1), bear_rgb, rgb)

        return {
            "rgb": rgb,
            "mask": mask,
            "signed_dist": signed_dist,
            "shell_mask": shell_mask,
        }

    def _sample_intervening_object_count(self, batch_size):
        b = int(batch_size)
        lo, hi = self.num_objects_range
        max_pos = max(0, hi)
        if max_pos == 0 or lo > 0:
            return torch.randint(lo, max_pos + 1, (b,), device=self.device)

        is_zero = torch.rand((b,), device=self.device) < self.zero_intervening_prob
        non_zero = torch.randint(1, max_pos + 1, (b,), device=self.device)
        return torch.where(is_zero, torch.zeros_like(non_zero), non_zero)

    def _apply_3d_lighting_and_shadows_batch(self, canvas, combined_mask, combined_height, combined_shell):
        b, _, ps, _ = canvas.shape
        if not combined_mask.any():
            return canvas

        az = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi) - torch.pi
        el = torch.rand((b, 1, 1), device=self.device) * 0.78 + 0.14
        cos_el = torch.cos(el)
        lx = cos_el * torch.cos(az)
        ly = cos_el * torch.sin(az)
        lz = torch.clamp(torch.sin(el), min=0.12, max=0.99)
        norm = torch.sqrt(lx ** 2 + ly ** 2 + lz ** 2) + 1e-6
        lx, ly, lz = lx / norm, ly / norm, lz / norm

        h_blur = self._gaussian_blur_bchw(combined_height.unsqueeze(1), kernel_size=3, sigma=0.65)[:, 0]
        h_pad = F.pad(h_blur.unsqueeze(1), (1, 1, 1, 1), mode="replicate")[:, 0]
        gx = 0.5 * (h_pad[:, 1:-1, 2:] - h_pad[:, 1:-1, :-2])
        gy = 0.5 * (h_pad[:, 2:, 1:-1] - h_pad[:, :-2, 1:-1])

        steepness = torch.rand((b, 1, 1), device=self.device) * 1.6 + 1.2
        nx = -gx * steepness
        ny = -gy * steepness
        nz = torch.ones_like(h_blur)
        n_norm = torch.sqrt(nx ** 2 + ny ** 2 + nz ** 2) + 1e-6
        nx, ny, nz = nx / n_norm, ny / n_norm, nz / n_norm

        ndotl = torch.clamp(nx * lx + ny * ly + nz * lz, -1.0, 1.0)
        lit_side = torch.clamp(ndotl, min=0.0)
        shade_side = torch.clamp(-ndotl, min=0.0)

        diffuse_gain = torch.rand((b, 1, 1), device=self.device) * 0.25 + 0.25
        shade_gain = torch.rand((b, 1, 1), device=self.device) * 0.25 + 0.28
        diffuse = (1.0 + diffuse_gain * lit_side - shade_gain * shade_side).unsqueeze(1)
        out = torch.where(combined_mask.unsqueeze(1), canvas * diffuse, canvas)

        lit_shell = combined_shell & combined_mask & (ndotl > 0.05)
        gloss_scale = torch.rand((b, 1, 1), device=self.device) * 0.45 + 0.30
        gloss_raw = torch.where(lit_shell, torch.pow(lit_side, 1.4) * gloss_scale, torch.zeros_like(lit_side))
        gloss_blur = self._gaussian_blur_bchw(gloss_raw.unsqueeze(1), kernel_size=3, sigma=0.45)
        gloss_col = torch.tensor([1.0, 0.99, 0.96], dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        out = torch.clamp(out + gloss_blur * gloss_col, 0.0, 1.0)

        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)
        shadow_len = (torch.rand((b, 1, 1), device=self.device) * 3.6 + 1.8) / torch.clamp(lz, min=0.20)
        shadow_strength = torch.rand((b, 1, 1), device=self.device) * 0.42 + 0.24
        b_idx = torch.arange(b, device=self.device).view(b, 1, 1)
        mask_f = combined_mask.float()

        fracs = torch.linspace(0.2, 1.0, steps=5, device=self.device).view(5, 1, 1, 1)
        dist_steps = fracs * shadow_len.unsqueeze(0)
        sx = torch.clamp(torch.round(xx.unsqueeze(0) + lx.unsqueeze(0) * dist_steps).long(), 0, ps - 1)
        sy = torch.clamp(torch.round(yy.unsqueeze(0) + ly.unsqueeze(0) * dist_steps).long(), 0, ps - 1)
        from_obj = mask_f[b_idx.unsqueeze(0), sy, sx]
        falloffs = torch.exp(-1.15 * fracs)
        shadow_field = (from_obj * falloffs * shadow_strength.unsqueeze(0)).amax(dim=0)

        shadow_blur = self._gaussian_blur_bchw(shadow_field.unsqueeze(1), kernel_size=3, sigma=0.65)[:, 0]
        cast_shadow = torch.where(~combined_mask, torch.clamp(shadow_blur, 0.0, 0.85), torch.zeros_like(shadow_blur))
        return torch.clamp(out * (1.0 - cast_shadow.unsqueeze(1)), 0.0, 1.0)

    def _apply_dust_layer_batch(self, canvas):
        b, _, ps, _ = canvas.shape
        out = canvas.clone()
        n_dust_per_item = torch.randint(
            self.num_dust_range[0], self.num_dust_range[1] + 1, (b,), device=self.device
        )
        max_dust = int(n_dust_per_item.max().item())
        if max_dust <= 0:
            return out

        yy = self.register_grid_yy.view(1, 1, ps, ps)
        xx = self.register_grid_xx.view(1, 1, ps, ps)

        dust_idx = torch.arange(max_dust, device=self.device).unsqueeze(0).expand(b, max_dust)
        active_2d = dust_idx < n_dust_per_item.unsqueeze(1)
        if not active_2d.any():
            return out

        size_ids_2d = torch.randint(0, len(self.DUST_SIZES), (b, max_dust), device=self.device)
        cols_2d = torch.rand((b, max_dust, 3), dtype=torch.float32, device=self.device) * 0.96 + 0.02
        y0_2d = torch.randint(0, ps, (b, max_dust), device=self.device).float()
        x0_2d = torch.randint(0, ps, (b, max_dust), device=self.device).float()

        y0_4d = y0_2d.view(b, max_dust, 1, 1)
        x0_4d = x0_2d.view(b, max_dust, 1, 1)
        act_4d = active_2d.view(b, max_dust, 1, 1)

        for s_id, (dh, dw) in enumerate(self.DUST_SIZES):
            m_s = act_4d & (size_ids_2d.view(b, max_dust, 1, 1) == s_id)
            if not m_s.any():
                continue
            m_box = m_s & (yy >= y0_4d) & (yy < y0_4d + dh) & (xx >= x0_4d) & (xx < x0_4d + dw)
            prio = torch.where(
                m_box,
                dust_idx.view(b, max_dust, 1, 1) + 1,
                torch.zeros_like(dust_idx).view(b, max_dust, 1, 1),
            )
            win_k = prio.argmax(dim=1)
            has_hit = prio.amax(dim=1) > 0
            if has_hit.any():
                chosen_col = torch.gather(
                    cols_2d.unsqueeze(2).unsqueeze(3).expand(b, max_dust, ps, ps, 3),
                    1,
                    win_k.view(b, 1, ps, ps, 1).expand(b, 1, ps, ps, 3),
                ).squeeze(1).permute(0, 3, 1, 2)
                out = torch.where(has_hit.unsqueeze(1).expand(b, 3, ps, ps), chosen_col, out)

        return torch.clamp(out, 0.0, 1.0)

    def _apply_realworld_augmentations_batch(self, canvas):
        b, _, ps, _ = canvas.shape
        out = canvas

        low_c_mask = torch.rand((b, 1, 1, 1), device=self.device) < 0.35
        if low_c_mask.any():
            c_scale = torch.rand((b, 1, 1, 1), device=self.device) * 0.35 + 0.52
            c_mean = out.mean(dim=(2, 3), keepdim=True)
            out = torch.where(low_c_mask, c_mean + (out - c_mean) * c_scale, out)

        hi_n_mask = torch.rand((b, 1, 1, 1), device=self.device) < 0.38
        if hi_n_mask.any():
            n_std = torch.rand((b, 1, 1, 1), device=self.device) * 0.045 + 0.015
            out = torch.where(hi_n_mask, out + torch.randn_like(out) * n_std, out)

        res_mask = torch.rand((b, 1, 1, 1), device=self.device) < 0.25
        if res_mask.any():
            low_ps = max(4, ps - 2)
            small = F.interpolate(out, size=(low_ps, low_ps), mode="bilinear", align_corners=False)
            up = F.interpolate(small, size=(ps, ps), mode="bilinear", align_corners=False)
            out = torch.where(res_mask, 0.75 * up + 0.25 * out, out)

        q_mask = torch.rand((b, 1, 1, 1), device=self.device) < 0.35
        if q_mask.any():
            levels = 32.0
            quant = torch.round(torch.clamp(out, 0.0, 1.0) * levels) / levels
            out = torch.where(q_mask, 0.6 * quant + 0.4 * out, out)

        return torch.clamp(out, 0.0, 1.0)

    def _compose_raw_scene_batch(
        self,
        batch_size,
        bg_helper,
        bg_pool=None,
        force_has_boundary=None,
    ):
        b = int(batch_size)
        ps = self.patch_size

        if bg_pool is not None and len(bg_pool) > 0:
            pick = np.random.randint(0, len(bg_pool), size=b)
            bg_np = np.asarray(bg_pool[pick], dtype=np.float32)
            canvas = torch.from_numpy(np.transpose(bg_np, (0, 3, 1, 2))).to(self.device)
        else:
            bg_np = bg_helper.generate_background_batch(batch_size=b)
            canvas = torch.from_numpy(np.transpose(bg_np, (0, 3, 1, 2))).to(self.device)

        bg_ref = canvas.clone()
        combined_mask = torch.zeros((b, ps, ps), dtype=torch.bool, device=self.device)
        combined_height = torch.zeros((b, ps, ps), dtype=torch.float32, device=self.device)
        combined_shell = torch.zeros((b, ps, ps), dtype=torch.bool, device=self.device)

        if force_has_boundary is False:
            cover_interior = torch.rand((b,), device=self.device) < 0.50
            if cover_interior.any():
                occ = self._generate_object_batch(
                    b,
                    (float(ps) * 2.5, 64.0),
                    placement_mode="cover_patch_interior",
                    base_ref_rgb=bg_ref,
                )
                act_m = cover_interior.view(b, 1, 1) & occ["mask"]
                canvas = torch.where(act_m.unsqueeze(1), occ["rgb"], canvas)
                combined_mask = combined_mask | act_m
                combined_shell = torch.zeros((b, ps, ps), dtype=torch.bool, device=self.device)
                h_val = torch.where(
                    act_m,
                    torch.tanh(torch.clamp(occ["signed_dist"], min=0.0) / 1.8) + 0.50,
                    torch.zeros_like(occ["signed_dist"]),
                )
                combined_height = torch.maximum(combined_height, h_val)
        else:
            n_objs = self._sample_intervening_object_count(b)
            max_objs = int(n_objs.max().item())
            for o_idx in range(max_objs):
                active = o_idx < n_objs
                if not active.any():
                    continue
                obj = self._generate_object_batch(
                    b, self.obj_diam_range, placement_mode="random", base_ref_rgb=bg_ref
                )
                act_m = active.view(b, 1, 1) & obj["mask"]
                canvas = torch.where(act_m.unsqueeze(1), obj["rgb"], canvas)
                combined_mask = combined_mask | act_m
                combined_shell = torch.where(act_m, False, combined_shell)
                combined_shell = combined_shell | (active.view(b, 1, 1) & obj["shell_mask"])
                h_val = torch.where(
                    act_m,
                    torch.tanh(torch.clamp(obj["signed_dist"], min=0.0) / 1.8) + 0.35 + 0.05 * (o_idx + 1),
                    torch.zeros_like(obj["signed_dist"]),
                )
                combined_height = torch.maximum(combined_height, h_val)

            if force_has_boundary is True:
                has_target = torch.ones((b,), dtype=torch.bool, device=self.device)
                t_mode = "intersect_patch"
            else:
                has_target = (
                    torch.randint(self.num_target_range[0], self.num_target_range[1] + 1, (b,), device=self.device) >= 1
                )
                t_mode = "random"

            if has_target.any():
                target = self._generate_object_batch(
                    b, self.target_diam_range, placement_mode=t_mode, base_ref_rgb=bg_ref
                )
                t_m = has_target.view(b, 1, 1) & target["mask"]
                canvas = torch.where(t_m.unsqueeze(1), target["rgb"], canvas)
                combined_mask = combined_mask | t_m
                combined_shell = torch.where(t_m, False, combined_shell)
                combined_shell = combined_shell | (has_target.view(b, 1, 1) & target["shell_mask"])
                t_h = torch.where(
                    t_m,
                    torch.tanh(torch.clamp(target["signed_dist"], min=0.0) / 1.8) + 0.60,
                    torch.zeros_like(target["signed_dist"]),
                )
                combined_height = torch.maximum(combined_height, t_h)

        center_mask_b = self.register_center_mask.unsqueeze(0).expand(b, -1, -1)
        visible_center_shell = combined_shell & center_mask_b
        labels = visible_center_shell.float()

        if self.lighting_prob > 0.0:
            apply_lighting = torch.rand((b,), device=self.device) < self.lighting_prob
            if apply_lighting.any():
                lit_canvas = self._apply_3d_lighting_and_shadows_batch(
                    canvas, combined_mask, combined_height, combined_shell
                )
                canvas = torch.where(apply_lighting.view(b, 1, 1, 1), lit_canvas, canvas)

        canvas = self._apply_dust_layer_batch(canvas)
        canvas = self._apply_realworld_augmentations_batch(canvas)
        canvas = self._to_grayscale_variant_batch(canvas)

        hsv_bhwc = self.batch_rgb01_to_hsv01_torch(canvas)
        return hsv_bhwc, labels

    def compose_auroray_batch(
        self,
        batch_size,
        bg_helper,
        bg_pool=None,
        force_has_boundary=None,
    ):
        b = int(batch_size)
        ps = self.patch_size

        if force_has_boundary is not True and force_has_boundary is not False:
            hsv_bhwc, labels = self._compose_raw_scene_batch(
                b, bg_helper=bg_helper, bg_pool=bg_pool, force_has_boundary=force_has_boundary
            )
            return hsv_bhwc.detach().cpu().numpy().astype(np.float32), labels.detach().cpu().numpy().astype(np.float32)

        out_hsv = torch.empty((b, ps, ps, 3), dtype=torch.float32, device=self.device)
        out_lbl = torch.zeros((b, ps, ps), dtype=torch.float32, device=self.device)
        filled = 0
        max_attempts = 16
        attempts = 0

        if force_has_boundary is True:
            while filled < b and attempts < max_attempts:
                attempts += 1
                cand_hsv, cand_lbl = self._compose_raw_scene_batch(
                    b - filled, bg_helper=bg_helper, bg_pool=bg_pool, force_has_boundary=True
                )
                valid = self.has_center_10x10_boundary_batch(cand_lbl, box_size=self.center_box_size, thresh=0.5)
                n_valid = int(valid.sum().item())
                if n_valid > 0:
                    out_hsv[filled : filled + n_valid] = cand_hsv[valid]
                    out_lbl[filled : filled + n_valid] = cand_lbl[valid]
                    filled += n_valid

            if filled < b:
                cand_hsv, cand_lbl = self._compose_raw_scene_batch(
                    b - filled, bg_helper=bg_helper, bg_pool=bg_pool, force_has_boundary=True
                )
                out_hsv[filled:] = cand_hsv
                out_lbl[filled:] = cand_lbl
        else:
            while filled < b and attempts < max_attempts:
                attempts += 1
                cand_hsv, cand_lbl = self._compose_raw_scene_batch(
                    b - filled, bg_helper=bg_helper, bg_pool=bg_pool, force_has_boundary=False
                )
                valid = ~self.has_center_10x10_boundary_batch(cand_lbl, box_size=self.center_box_size, thresh=0.5)
                n_valid = int(valid.sum().item())
                if n_valid > 0:
                    out_hsv[filled : filled + n_valid] = cand_hsv[valid]
                    out_lbl[filled : filled + n_valid] = cand_lbl[valid]
                    filled += n_valid

            if filled < b:
                cand_hsv, _ = self._compose_raw_scene_batch(
                    b - filled, bg_helper=bg_helper, bg_pool=bg_pool, force_has_boundary=False
                )
                out_hsv[filled:] = cand_hsv
                out_lbl[filled:] = 0.0

        return out_hsv.detach().cpu().numpy().astype(np.float32), out_lbl.detach().cpu().numpy().astype(np.float32)

    def compose_auroray_sample(
        self,
        bg_helper,
        bg_pool=None,
        force_has_boundary=None,
    ):
        hsv_b, lbl_b = self.compose_auroray_batch(
            batch_size=1,
            bg_helper=bg_helper,
            bg_pool=bg_pool,
            force_has_boundary=force_has_boundary,
        )
        return hsv_b[0], lbl_b[0]

    def _compose_wall_or_indoor_neg_batch(self, batch_size, mode_name, bg_helper=None, bg_pool=None):
        """Generate indoor/wall negative batches with HSV (B, ps, ps, 3) and all-zero labels (B, ps, ps)."""
        b = int(batch_size)
        ps = self.patch_size
        yy = self.register_grid_yy.unsqueeze(0).expand(b, -1, -1)
        xx = self.register_grid_xx.unsqueeze(0).expand(b, -1, -1)
        denom = max(1.0, float(ps - 1))

        base_col = self._rand_color_batch(b, 0.12, 0.90)
        if bg_pool is not None and len(bg_pool) > 0:
            use_pool = (torch.rand((b, 1, 1, 1), device=self.device) < 0.35).float()
            pick = np.random.randint(0, len(bg_pool), size=b)
            pool_rgb = (
                torch.from_numpy(np.asarray(bg_pool[pick], dtype=np.float32))
                .to(self.device)
                .permute(0, 3, 1, 2)
            )
            pool_mean = pool_rgb.mean(dim=(2, 3), keepdim=True)
            base_col = use_pool * pool_mean + (1.0 - use_pool) * base_col

        if mode_name == "neg_plain_wall":
            ang = torch.rand((b, 1, 1), device=self.device) * (2.0 * torch.pi)
            grad_amp = torch.rand((b, 1, 1, 1), device=self.device) * 0.035 + 0.005
            proj = torch.clamp(
                ((xx - denom * 0.5) * torch.cos(ang) + (yy - denom * 0.5) * torch.sin(ang))
                / max(1.0, ps * 0.8),
                -1.0,
                1.0,
            ).unsqueeze(1)
            c2 = torch.clamp(
                base_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.04,
                0.03,
                0.97,
            )
            mix_t = (0.5 + 0.5 * proj) * grad_amp
            rgb = (1.0 - mix_t) * base_col + mix_t * c2

            lx = torch.rand((b, 1, 1, 1), device=self.device) * ps
            ly = torch.rand((b, 1, 1, 1), device=self.device) * ps
            sig = ps * (torch.rand((b, 1, 1, 1), device=self.device) * 0.9 + 0.7)
            lamp = torch.exp(
                -((xx.unsqueeze(1) - lx) ** 2 + (yy.unsqueeze(1) - ly) ** 2) / (2.0 * sig ** 2)
            )
            lamp_gain = (torch.rand((b, 1, 1, 1), device=self.device) - 0.5) * 0.08
            rgb = rgb * (1.0 + lamp * lamp_gain)

            grain_std = torch.rand((b, 1, 1, 1), device=self.device) * 0.015 + 0.003
            rgb = rgb + torch.randn_like(rgb) * grain_std

        elif mode_name == "neg_panel_wall":
            c2 = torch.clamp(
                base_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.09,
                0.03,
                0.97,
            )
            rgb = base_col.expand(b, 3, ps, ps).clone()
            seam_pos = torch.randint(2, max(3, ps - 2), (b,), device=self.device)
            is_vert = torch.rand((b,), device=self.device) < 0.5
            v_m = (
                is_vert.view(b, 1, 1, 1)
                * ((xx.unsqueeze(1) - seam_pos.view(b, 1, 1, 1).float()).abs() <= 1.1).float()
            )
            h_m = (
                (~is_vert).view(b, 1, 1, 1)
                * ((yy.unsqueeze(1) - seam_pos.view(b, 1, 1, 1).float()).abs() <= 1.1).float()
            )
            seam_mask = self._gaussian_blur_bchw(
                torch.clamp(v_m + h_m, 0.0, 1.0), kernel_size=3, sigma=0.7
            )
            rgb = (1.0 - 0.45 * seam_mask) * rgb + (0.45 * seam_mask) * c2
            rgb = rgb + torch.randn_like(rgb) * 0.012

        elif mode_name == "neg_subtle_texture_wall":
            fbm = self._fbm_2d_batch(b, base_res_list=(4, 8), weights=(0.5, 0.5)).unsqueeze(1)
            fine = torch.randn((b, 1, ps, ps), device=self.device) * 0.025
            mix_t = torch.clamp(0.6 * fbm + 0.4 * (0.5 + fine), 0.0, 1.0)
            c2 = torch.clamp(
                base_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.10,
                0.03,
                0.97,
            )
            rgb = (1.0 - mix_t * 0.25) * base_col + (mix_t * 0.25) * c2
            rgb = self._gaussian_blur_bchw(rgb, kernel_size=3, sigma=0.55)

        elif mode_name == "neg_bookshelf_dense":
            rgb = base_col.expand(b, 3, ps, ps).clone()
            n_items = 6
            for _ in range(n_items):
                x0 = torch.randint(0, max(1, ps - 2), (b, 1, 1), device=self.device).float()
                w = torch.randint(1, 5, (b, 1, 1), device=self.device).float()
                y0 = torch.randint(0, max(1, ps - 3), (b, 1, 1), device=self.device).float()
                h = torch.randint(2, max(3, ps), (b, 1, 1), device=self.device).float()
                m = ((xx >= x0) & (xx < x0 + w) & (yy >= y0) & (yy < y0 + h)).unsqueeze(1).float()
                m = self._gaussian_blur_bchw(m, kernel_size=3, sigma=0.45)
                item_col = torch.clamp(
                    base_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.22,
                    0.03,
                    0.97,
                )
                rgb = (1.0 - m * 0.65) * rgb + (m * 0.65) * item_col

        else:
            pitch = torch.rand((b, 1, 1, 1), device=self.device) * 3.0 + 3.0
            gx = torch.abs(((xx.unsqueeze(1) % pitch) / pitch) - 0.5) * 2.0
            gy = torch.abs(((yy.unsqueeze(1) % pitch) / pitch) - 0.5) * 2.0
            line_m = torch.clamp(
                torch.maximum((gx > 0.84).float(), (gy > 0.84).float()), 0.0, 1.0
            )
            line_m = self._gaussian_blur_bchw(line_m, kernel_size=3, sigma=0.5)
            c2 = torch.clamp(
                base_col + (torch.rand((b, 3, 1, 1), device=self.device) - 0.5) * 0.14,
                0.03,
                0.97,
            )
            rgb = (1.0 - 0.45 * line_m) * base_col + (0.45 * line_m) * c2
            rgb = rgb + torch.randn_like(rgb) * 0.012

        rgb = self._to_grayscale_variant_batch(torch.clamp(rgb, 0.0, 1.0))
        hsv_bhwc = self.batch_rgb01_to_hsv01_torch(rgb)
        labels = torch.zeros((b, ps, ps), dtype=torch.float32, device=self.device)
        return hsv_bhwc, labels

    def compose_wall_neg_batch(self, batch_size, mode_name, bg_helper=None, bg_pool=None):
        hsv_bhwc, labels = self._compose_wall_or_indoor_neg_batch(
            batch_size=batch_size,
            mode_name=mode_name,
            bg_helper=bg_helper,
            bg_pool=bg_pool,
        )
        return hsv_bhwc.detach().cpu().numpy().astype(np.float32), labels.detach().cpu().numpy().astype(np.float32)

    def _gen_neg_panel_wall(self, bg_helper, bg_pool=None):
        hsv_b, lbl_b = self.compose_wall_neg_batch(
            1, "neg_panel_wall", bg_helper=bg_helper, bg_pool=bg_pool
        )
        return hsv_b[0], lbl_b[0]

    def _gen_neg_plain_wall(self, bg_helper, bg_pool=None):
        hsv_b, lbl_b = self.compose_wall_neg_batch(
            1, "neg_plain_wall", bg_helper=bg_helper, bg_pool=bg_pool
        )
        return hsv_b[0], lbl_b[0]

    def _gen_neg_subtle_texture_wall(self, bg_helper, bg_pool=None):
        hsv_b, lbl_b = self.compose_wall_neg_batch(
            1, "neg_subtle_texture_wall", bg_helper=bg_helper, bg_pool=bg_pool
        )
        return hsv_b[0], lbl_b[0]

    def _gen_neg_bookshelf_dense(self, bg_helper, bg_pool=None):
        hsv_b, lbl_b = self.compose_wall_neg_batch(
            1, "neg_bookshelf_dense", bg_helper=bg_helper, bg_pool=bg_pool
        )
        return hsv_b[0], lbl_b[0]

    def _gen_neg_grid_floor(self, bg_helper, bg_pool=None):
        hsv_b, lbl_b = self.compose_wall_neg_batch(
            1, "neg_grid_floor", bg_helper=bg_helper, bg_pool=bg_pool
        )
        return hsv_b[0], lbl_b[0]

    def _gen_pos_visible_shell(self, bg_helper, bg_pool=None):
        return self.compose_auroray_sample(bg_helper, bg_pool, force_has_boundary=True)

    def _gen_neg_no_visible_shell(self, bg_helper, bg_pool=None):
        return self.compose_auroray_sample(bg_helper, bg_pool, force_has_boundary=False)

    def save_pattern_samples_grid(self, pattern_name, hsv_samples, n_show=10):
        os.makedirs(self.preview_dir, exist_ok=True)
        out_path = os.path.join(self.preview_dir, f"{pattern_name}_samples_grid.png")

        count = min(int(n_show), len(hsv_samples))
        indices = np.random.choice(len(hsv_samples), size=count, replace=False) if len(hsv_samples) > 0 else []

        fig, axes = plt.subplots(1, max(1, count), figsize=(2.2 * max(1, count), 2.5))
        if count == 1:
            axes = [axes]

        for i, idx in enumerate(indices):
            ax = axes[i]
            patch_hsv = np.clip(hsv_samples[idx], 0.0, 1.0)
            patch_hsv_u8 = np.clip(patch_hsv * 255.0, 0, 255).astype(np.uint8)
            patch_rgb = cv2.cvtColor(patch_hsv_u8, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
            ax.imshow(cv2.resize(patch_rgb, (128, 128), interpolation=cv2.INTER_NEAREST))
            ax.set_title(f"{pattern_name}\n#{i + 1}", fontsize=7, fontweight="bold")
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out_path
