import os
import time
import numpy as np
import torch
from tqdm import tqdm

from .background_data_helper import BackgroundDataHelper
from .object_data_helper import ObjectDataHelper


class V1TrainingDataGenerator:
    """Fast GPU-batched Auroray synthetic HSV patch generator (default 16x16 boundary labels) and cache manager."""

    WALL_NEG_PATTERNS = (
        "neg_panel_wall",
        "neg_plain_wall",
        "neg_subtle_texture_wall",
        "neg_bookshelf_dense",
        "neg_grid_floor",
    )

    def __init__(
        self,
        patch_size=16,
        stride=10,
        cache_dir="./space/cache/v1_filter",
        preview_dir="./space/model",
        force_regenerate=False,
        bg_pool_size=5000,
        gen_batch_size=4096,
        obj_helper=None,
        bg_helper=None,
        device=None,
    ):
        self.patch_size = int(patch_size)
        self.stride = max(1, int(stride))
        self.label_dim = self.patch_size * self.patch_size
        self.center = self.patch_size // 2
        self.cache_dir = cache_dir
        self.preview_dir = preview_dir
        self.force_regenerate = bool(force_regenerate)
        self.bg_pool_size = int(bg_pool_size)
        self.gen_batch_size = max(1, int(gen_batch_size))

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.obj_helper = obj_helper if obj_helper is not None else ObjectDataHelper(
            patch_size=self.patch_size,
            stride=self.stride,
            cache_dir=cache_dir,
            preview_dir=preview_dir,
            device=self.device,
        )
        self.bg_helper = bg_helper if bg_helper is not None else BackgroundDataHelper(
            patch_size=self.patch_size,
            cache_dir=cache_dir,
            preview_dir=preview_dir,
            device=self.device,
        )

        self.positive_subpatterns = list(self.obj_helper.POSITIVE_SUBPATTERNS)
        self.negative_subpatterns = (
            list(self.obj_helper.NEGATIVE_SUBPATTERNS) + list(self.bg_helper.NEGATIVE_SUBPATTERNS)
        )

        self.positive_weights = dict(self.obj_helper.POSITIVE_WEIGHTS)
        self.negative_weights = {}
        self.negative_weights.update(self.obj_helper.NEGATIVE_WEIGHTS)
        self.negative_weights.update(self.bg_helper.NEGATIVE_WEIGHTS)

        self.bg_pool = None
        self._custom_patterns = set()

        coords_1d = np.linspace(-1.0, 1.0, num=self.patch_size, dtype=np.float32)
        grid_y, grid_x = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        self._coord_flat = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=0).reshape(-1).astype(np.float32)

        self.pattern_registry = {}
        self._rebuild_default_registry()

    def _rebuild_default_registry(self):
        default_map = {
            "auroray_pos_visible_shell": lambda: self.obj_helper.compose_auroray_sample(
                self.bg_helper, self.bg_pool, force_has_boundary=True
            ),
            "auroray_neg_no_visible_shell": lambda: self.obj_helper.compose_auroray_sample(
                self.bg_helper, self.bg_pool, force_has_boundary=False
            ),
            "neg_bg_only": lambda: (
                self.bg_helper._gen_neg_bg_only(self.bg_pool)[0],
                np.zeros((self.patch_size, self.patch_size), dtype=np.float32),
            ),
        }
        for pat_name in self.WALL_NEG_PATTERNS:
            def _make_wall_fn(name):
                def _fn():
                    hsv_b, lbl_b = self.obj_helper.compose_wall_neg_batch(
                        1, mode_name=name, bg_helper=self.bg_helper, bg_pool=self.bg_pool
                    )
                    return hsv_b[0], lbl_b[0]
                return _fn
            default_map[pat_name] = _make_wall_fn(pat_name)

        for name, fn in default_map.items():
            if name not in self._custom_patterns:
                self.pattern_registry[name] = fn

    def _prepare_pools(self, log_func=print):
        if self.bg_pool is None or self.force_regenerate:
            self.bg_pool = self.bg_helper.get_or_create_pool(
                pool_size=self.bg_pool_size,
                force_regenerate=self.force_regenerate,
                log_func=log_func,
                save_preview=True,
            )
            self._rebuild_default_registry()

    def register_pattern(self, name, generator_fn, is_positive=False, weight=1.0):
        self._custom_patterns.add(name)
        self.pattern_registry[name] = generator_fn
        if is_positive:
            if name not in self.positive_subpatterns:
                self.positive_subpatterns.append(name)
            self.positive_weights[name] = float(weight)
        else:
            if name not in self.negative_subpatterns:
                self.negative_subpatterns.append(name)
            self.negative_weights[name] = float(weight)

    def _is_positive_pattern(self, pattern_name):
        return (
            pattern_name in self.positive_subpatterns
            or pattern_name.startswith("pos_")
            or "_pos_" in pattern_name
        )

    def _get_cache_subdir(self):
        return os.path.join(self.cache_dir, f"ps{self.patch_size}_s{self.stride}_auroray")

    def _get_pattern_cache_path(self, pattern_name, n_samples, split_tag=""):
        sub_dir = self._get_cache_subdir()
        os.makedirs(sub_dir, exist_ok=True)
        suffix = f"_{split_tag}" if split_tag else ""
        return os.path.join(sub_dir, f"{pattern_name}{suffix}_n{n_samples}.npz")

    def _find_reusable_cache_path(self, pattern_name, n_samples, split_tag=""):
        sub_dir = self._get_cache_subdir()
        if not os.path.isdir(sub_dir):
            return None

        suffix = f"_{split_tag}" if split_tag else ""
        exact_path = os.path.join(sub_dir, f"{pattern_name}{suffix}_n{n_samples}.npz")
        if os.path.exists(exact_path):
            with np.load(exact_path) as data:
                if data["y"].ndim == 2 and data["y"].shape[1] == self.label_dim:
                    return exact_path

        prefix = f"{pattern_name}{suffix}_n"
        for fname in sorted(os.listdir(sub_dir)):
            if fname.startswith(prefix) and fname.endswith(".npz"):
                candidate = os.path.join(sub_dir, fname)
                with np.load(candidate) as data:
                    if len(data["X"]) >= n_samples and data["y"].ndim == 2 and data["y"].shape[1] == self.label_dim:
                        return candidate
        return None

    def _compute_batch_features(self, hsv_batch, compute_features_func):
        b = hsv_batch.shape[0]
        hsv_batch = np.clip(hsv_batch, 0.0, 1.0).astype(np.float32)
        patch_flat = np.transpose(hsv_batch, (0, 3, 1, 2)).reshape(b, -1).astype(np.float32)

        sample_feat = np.asarray(compute_features_func(hsv_batch[0]), dtype=np.float32)
        expected_dim = int(sample_feat.shape[0])

        if expected_dim == patch_flat.shape[1]:
            return patch_flat
        if expected_dim == patch_flat.shape[1] + self._coord_flat.shape[0]:
            coords_b = np.broadcast_to(self._coord_flat[None, :], (b, self._coord_flat.shape[0])).copy()
            return np.concatenate([patch_flat, coords_b], axis=1)

        out = np.empty((b, expected_dim), dtype=np.float32)
        out[0] = sample_feat
        for i in range(1, b):
            out[i] = np.asarray(compute_features_func(hsv_batch[i]), dtype=np.float32)
        return out

    def _generate_pattern_batch_raw(self, pattern_name, batch_size):
        b = int(batch_size)
        ps = self.patch_size

        if pattern_name == "auroray_pos_visible_shell":
            hsv_b, lbl_ps = self.obj_helper.compose_auroray_batch(
                b, self.bg_helper, self.bg_pool, force_has_boundary=True
            )
            return hsv_b, lbl_ps.reshape(b, self.label_dim).astype(np.float32)

        if pattern_name == "auroray_neg_no_visible_shell":
            hsv_b, lbl_ps = self.obj_helper.compose_auroray_batch(
                b, self.bg_helper, self.bg_pool, force_has_boundary=False
            )
            return hsv_b, lbl_ps.reshape(b, self.label_dim).astype(np.float32)

        if pattern_name in self.WALL_NEG_PATTERNS:
            hsv_b, lbl_ps = self.obj_helper.compose_wall_neg_batch(
                b,
                mode_name=pattern_name,
                bg_helper=self.bg_helper,
                bg_pool=self.bg_pool,
            )
            return hsv_b, lbl_ps.reshape(b, self.label_dim).astype(np.float32)

        if pattern_name == "neg_bg_only":
            if self.bg_pool is not None and len(self.bg_pool) > 0:
                idx = np.random.randint(0, len(self.bg_pool), size=b)
                rgb_b = np.asarray(self.bg_pool[idx], dtype=np.float32)
            else:
                rgb_b = self.bg_helper.generate_background_batch(batch_size=b)
            rgb_t = torch.from_numpy(np.transpose(rgb_b, (0, 3, 1, 2))).to(self.device)
            hsv_b = self.bg_helper.batch_rgb01_to_hsv01_torch(rgb_t).detach().cpu().numpy().astype(np.float32)
            return hsv_b, np.zeros((b, self.label_dim), dtype=np.float32)

        gen_fn = self.pattern_registry[pattern_name]
        hsv_list, y_list = [], []
        for _ in range(b):
            p_hsv, lbl = gen_fn()
            p_hsv = np.clip(p_hsv, 0.0, 1.0).astype(np.float32)
            lbl = np.asarray(lbl, dtype=np.float32)
            assert p_hsv.shape == (ps, ps, 3), f"Invalid patch shape: {p_hsv.shape}"
            if lbl.shape == (ps, ps):
                lbl = lbl.reshape(-1)
            assert lbl.shape == (self.label_dim,), f"Invalid label shape: {lbl.shape}"
            hsv_list.append(p_hsv)
            y_list.append(lbl)
        return np.stack(hsv_list, axis=0), np.stack(y_list, axis=0)

    def _save_pattern_preview_if_needed(self, pattern_name, hsv_preview_list, log_func=print):
        if not hsv_preview_list:
            return
        preview_arr = np.stack(hsv_preview_list[:10], axis=0)
        grid_path = self.obj_helper.save_pattern_samples_grid(
            pattern_name=pattern_name,
            hsv_samples=preview_arr,
            n_show=10,
        )
        log_func(f"[PREVIEW] Saved '{pattern_name}' sample grid (10) to {os.path.abspath(grid_path)}")

    def get_or_create_pattern_data(
        self, pattern_name, n_samples, compute_features_func, log_func=print, split_tag=""
    ):
        if pattern_name not in self.pattern_registry:
            raise ValueError(
                f"Unknown pattern_name: '{pattern_name}'. Available: {list(self.pattern_registry.keys())}"
            )

        n_samples = int(n_samples)
        if n_samples <= 0:
            sample_feat = np.asarray(
                compute_features_func(np.zeros((self.patch_size, self.patch_size, 3), dtype=np.float32))
            )
            return np.empty((0, sample_feat.shape[-1]), dtype=np.float32), np.empty((0, self.label_dim), dtype=np.float32)

        self._prepare_pools(log_func=log_func)

        if not self.force_regenerate:
            reusable_path = self._find_reusable_cache_path(pattern_name, n_samples, split_tag=split_tag)
            if reusable_path is not None:
                with np.load(reusable_path) as data:
                    X_pat = data["X"][:n_samples].astype(np.float32)
                    y_pat = data["y"][:n_samples].astype(np.float32)
                log_func(
                    f"[CACHE HIT] Loaded auroray {self.patch_size}x{self.patch_size} pattern '{pattern_name}' "
                    f"({split_tag or 'default'}) ({len(X_pat):,} samples) from {reusable_path}"
                )
                if not split_tag:
                    hsv_prev, _ = self._generate_pattern_batch_raw(pattern_name, min(10, n_samples))
                    self._save_pattern_preview_if_needed(pattern_name, list(hsv_prev[:10]), log_func=log_func)
                return X_pat, y_pat

        cache_path = self._get_pattern_cache_path(pattern_name, n_samples, split_tag=split_tag)

        first_b = min(self.gen_batch_size, n_samples)
        first_hsv_b, first_y_b = self._generate_pattern_batch_raw(pattern_name, first_b)
        first_feat_b = self._compute_batch_features(first_hsv_b, compute_features_func)

        feat_dim = int(first_feat_b.shape[1])
        X_pat = np.empty((n_samples, feat_dim), dtype=np.float32)
        y_pat = np.empty((n_samples, self.label_dim), dtype=np.float32)

        X_pat[:first_b] = first_feat_b
        y_pat[:first_b] = first_y_b
        hsv_preview = [first_hsv_b[i] for i in range(min(10, first_b))]

        desc_tag = f"{pattern_name}:{split_tag}" if split_tag else pattern_name
        with tqdm(total=n_samples, initial=first_b, desc=f"Gen [{desc_tag}]", leave=False) as pbar:
            cur = first_b
            while cur < n_samples:
                step_b = min(self.gen_batch_size, n_samples - cur)
                hsv_b, y_b = self._generate_pattern_batch_raw(pattern_name, step_b)
                feat_b = self._compute_batch_features(hsv_b, compute_features_func)

                X_pat[cur : cur + step_b] = feat_b
                y_pat[cur : cur + step_b] = y_b

                if not split_tag and len(hsv_preview) < 10:
                    need = 10 - len(hsv_preview)
                    for i in range(min(need, step_b)):
                        hsv_preview.append(hsv_b[i])

                cur += step_b
                pbar.update(step_b)

        np.savez(cache_path, X=X_pat, y=y_pat)
        log_func(
            f"[CACHE SAVE] Saved auroray {self.patch_size}x{self.patch_size} pattern '{pattern_name}' "
            f"({n_samples:,} samples) to {cache_path}"
        )
        if not split_tag:
            self._save_pattern_preview_if_needed(pattern_name, hsv_preview, log_func=log_func)
        return X_pat, y_pat

    def _resolve_pattern_list(self, patterns):
        raw_list = list(self.pattern_registry.keys()) if patterns is None else list(patterns)
        resolved = []
        for p in raw_list:
            if p == "positive":
                for sub_p in self.positive_subpatterns:
                    if sub_p not in resolved:
                        resolved.append(sub_p)
            elif p == "negative":
                for sub_p in self.negative_subpatterns:
                    if sub_p not in resolved:
                        resolved.append(sub_p)
            elif p not in resolved:
                resolved.append(p)
        return resolved

    def _allocate_counts(self, patterns, total_count, is_pos_group):
        if not patterns or total_count <= 0:
            return {}

        if is_pos_group:
            weights = np.array([self.positive_weights.get(p, 1.0) for p in patterns], dtype=np.float64)
        else:
            weights = np.array([self.negative_weights.get(p, 1.0) for p in patterns], dtype=np.float64)

        weights = weights / weights.sum()
        raw_counts = np.floor(weights * total_count).astype(int)
        raw_counts = np.maximum(1, raw_counts)

        diff = total_count - int(raw_counts.sum())
        if diff > 0:
            order = np.argsort(-weights)
            for i in range(diff):
                raw_counts[order[i % len(patterns)]] += 1
        elif diff < 0:
            order = np.argsort(weights)
            for i in range(-diff):
                idx = order[i % len(patterns)]
                if raw_counts[idx] > 1:
                    raw_counts[idx] -= 1

        return {p: int(c) for p, c in zip(patterns, raw_counts)}

    def generate_training_data(
        self,
        num_samples,
        compute_features_func,
        log_func=print,
        patterns=None,
        balance_pos_neg=True,
        shuffle=True,
        seed=None,
        split_tag="",
    ):
        start_t = time.time()
        rng_state = None
        if seed is not None:
            rng_state = (np.random.get_state(), torch.get_rng_state())
            np.random.seed(int(seed))
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))

        try:
            all_patterns = self._resolve_pattern_list(patterns)

            pos_patterns = [p for p in all_patterns if self._is_positive_pattern(p)]
            neg_patterns = [p for p in all_patterns if not self._is_positive_pattern(p)]

            if balance_pos_neg and len(pos_patterns) > 0 and len(neg_patterns) > 0:
                pos_total = num_samples // 2
                neg_total = num_samples - pos_total

                counts = {}
                counts.update(self._allocate_counts(pos_patterns, pos_total, is_pos_group=True))
                counts.update(self._allocate_counts(neg_patterns, neg_total, is_pos_group=False))
            else:
                counts = self._allocate_counts(all_patterns, num_samples, is_pos_group=False)

            log_func(
                f"Preparing auroray HSV {self.patch_size}x{self.patch_size} (stride={self.stride}) data "
                f"({split_tag or 'train'}) across {len(counts)} patterns "
                f"(pos={len(pos_patterns)}, neg={len(neg_patterns)}, "
                f"bg_pool={self.bg_pool_size:,}, gen_batch_size={self.gen_batch_size:,}, "
                f"device='{self.device}', cache_dir='{self.cache_dir}')..."
            )

            X_list, y_list = [], []
            for pat_name, n_pat in counts.items():
                X_pat, y_pat = self.get_or_create_pattern_data(
                    pattern_name=pat_name,
                    n_samples=n_pat,
                    compute_features_func=compute_features_func,
                    log_func=log_func,
                    split_tag=split_tag,
                )
                X_list.append(X_pat)
                y_list.append(y_pat)

            X_features = np.concatenate(X_list, axis=0)
            y_targets = np.concatenate(y_list, axis=0)

            if shuffle:
                perm = np.random.permutation(len(X_features))
                X_features = X_features[perm]
                y_targets = y_targets[perm]

            if len(X_features) > num_samples:
                X_features = X_features[:num_samples]
                y_targets = y_targets[:num_samples]

            log_func(
                f"Auroray HSV {self.patch_size}x{self.patch_size} data ({split_tag or 'train'}) "
                f"ready ({len(X_features):,} samples) in {time.time() - start_t:.2f}s"
            )
            return X_features, y_targets
        finally:
            if rng_state is not None:
                np.random.set_state(rng_state[0])
                torch.set_rng_state(rng_state[1])