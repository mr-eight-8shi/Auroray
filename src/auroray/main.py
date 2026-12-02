import argparse
import functools
import inspect
import os
import shutil
import sys
import numpy as np
import torch
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import tomllib
except ImportError:
    try:
        import toml as tomllib
    except ImportError:
        tomllib = None

from .core import V1Filter
from .eval import (
    BIPEDEvaluator,
    BSDS500Evaluator,
    NYUDepthEvaluator,
    SampleImageEvaluator,
    ExecutionSpeedBenchmark,
)
from .ui import BoundaryVisualizer, SyntheticOverviewGenerator, V1Extractor, PatchPipelineVisualizer


ALL_EVAL_METHODS = ("v1", "canny", "sobel", "laplacian", "hed", "pidinet")


class SimpleConfig:
    """Configuration container loaded from app.toml for Auroray."""

    default_toml_path = "app.toml"
    default_dataset_dir = "dataset"
    default_log_dir = "log"
    default_space_dir = "space"
    default_bsds500_mat_dir = None
    default_bsds500_img_dir = None
    default_bsds500_tolerance = 2
    default_biped_dir = None
    default_biped_img_dir = None
    default_biped_gt_dir = None
    default_biped_tolerance = 2
    default_nyu_depth_dir = None
    default_nyu_depth_img_dir = None
    default_nyu_depth_depth_dir = None
    default_nyu_depth_tolerance = 2
    default_sample_image_dir = None
    default_sample_image_gt_dir = None
    default_sample_image_tolerance = 2
    default_splits = ("test",)
    default_biped_splits = ("test",)
    default_nyu_depth_splits = ("val",)

    def __init__(self, toml_path=None):
        raw_path = self.default_toml_path if toml_path is None else toml_path
        self.dataset_dir = self.default_dataset_dir
        self.log_dir = self.default_log_dir
        self.space_dir = self.default_space_dir
        self.bsds500_mat_dir = self.default_bsds500_mat_dir
        self.bsds500_img_dir = self.default_bsds500_img_dir
        self.bsds500_tolerance = self.default_bsds500_tolerance
        self.biped_dir = self.default_biped_dir
        self.biped_img_dir = self.default_biped_img_dir
        self.biped_gt_dir = self.default_biped_gt_dir
        self.biped_tolerance = self.default_biped_tolerance
        self.nyu_depth_dir = self.default_nyu_depth_dir
        self.nyu_depth_img_dir = self.default_nyu_depth_img_dir
        self.nyu_depth_depth_dir = self.default_nyu_depth_depth_dir
        self.nyu_depth_tolerance = self.default_nyu_depth_tolerance
        self.sample_image_dir = self.default_sample_image_dir
        self.sample_image_gt_dir = self.default_sample_image_gt_dir
        self.sample_image_tolerance = self.default_sample_image_tolerance
        self.hed_repo_dir = None
        self.hed_weights = None
        self.pidinet_repo_dir = None
        self.pidinet_weights = None
        self.pidinet_config = "carv4"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        resolved_toml = self._resolve_toml_path(raw_path)
        self.toml_path = resolved_toml

        if tomllib and resolved_toml and os.path.exists(resolved_toml):
            try:
                mode = "rb" if hasattr(tomllib, "load") else "r"
                with open(resolved_toml, mode) as f:
                    data = tomllib.load(f)
                    app_conf = data.get("app", data)
                    self.dataset_dir = app_conf.get("dataset_dir", self.dataset_dir)
                    self.log_dir = app_conf.get("log_dir", self.log_dir)
                    self.space_dir = app_conf.get("space_dir", self.space_dir)
                    self.bsds500_mat_dir = app_conf.get("bsds500_mat_dir", self.bsds500_mat_dir)
                    self.bsds500_img_dir = app_conf.get("bsds500_img_dir", self.bsds500_img_dir)
                    if "bsds500_tolerance" in app_conf:
                        self.bsds500_tolerance = self.parse_tolerance(
                            app_conf["bsds500_tolerance"],
                            default=self.default_bsds500_tolerance,
                        )
                    self.biped_dir = (
                        app_conf.get("biped_dir")
                        or app_conf.get("biped_root")
                        or self.biped_dir
                    )
                    self.biped_img_dir = app_conf.get("biped_img_dir", self.biped_img_dir)
                    self.biped_gt_dir = (
                        app_conf.get("biped_gt_dir")
                        or app_conf.get("biped_edge_dir")
                        or self.biped_gt_dir
                    )
                    if "biped_tolerance" in app_conf:
                        self.biped_tolerance = self.parse_tolerance(
                            app_conf["biped_tolerance"],
                            default=self.default_biped_tolerance,
                        )
                    self.nyu_depth_dir = (
                        app_conf.get("nyu_depth_dir")
                        or app_conf.get("nyu_depth_root")
                        or self.nyu_depth_dir
                    )
                    self.nyu_depth_img_dir = app_conf.get(
                        "nyu_depth_img_dir", self.nyu_depth_img_dir
                    )
                    self.nyu_depth_depth_dir = app_conf.get(
                        "nyu_depth_depth_dir", self.nyu_depth_depth_dir
                    )
                    if "nyu_depth_tolerance" in app_conf:
                        self.nyu_depth_tolerance = self.parse_tolerance(
                            app_conf["nyu_depth_tolerance"],
                            default=self.default_nyu_depth_tolerance,
                        )
                    self.sample_image_dir = (
                        app_conf.get("sample_image_dir")
                        or app_conf.get("sample_dir")
                        or self.sample_image_dir
                    )
                    self.sample_image_gt_dir = app_conf.get(
                        "sample_image_gt_dir", self.sample_image_gt_dir
                    )
                    if "sample_image_tolerance" in app_conf:
                        self.sample_image_tolerance = self.parse_tolerance(
                            app_conf["sample_image_tolerance"],
                            default=self.default_sample_image_tolerance,
                        )
                    self.hed_repo_dir = app_conf.get("hed_repo_dir", self.hed_repo_dir)
                    self.hed_weights = (
                        app_conf.get("hed_weights")
                        or app_conf.get("hed_ckpt")
                        or self.hed_weights
                    )
                    self.pidinet_repo_dir = app_conf.get(
                        "pidinet_repo_dir", self.pidinet_repo_dir
                    )
                    self.pidinet_weights = (
                        app_conf.get("pidinet_weights")
                        or app_conf.get("pidinet_ckpt")
                        or self.pidinet_weights
                    )
                    self.pidinet_config = (
                        app_conf.get("pidinet_config")
                        or app_conf.get("pidinet_model_type")
                        or self.pidinet_config
                    )
            except Exception as e:
                print(f"[Auroray] Failed to load [{resolved_toml}]: {e}. Using default settings.")

        if not self.biped_dir:
            self.biped_dir = os.path.join(self.dataset_dir, "BIPED")

        if not self.nyu_depth_dir:
            nyu_cand = os.path.join(self.dataset_dir, "NYU-DEPTH")
            abs_nyu_cand = r"D:\WORKSPACE\AURORAYAI\DATASET\NYU-DEPTH"
            if os.path.exists(nyu_cand):
                self.nyu_depth_dir = nyu_cand
            elif os.path.exists(abs_nyu_cand):
                self.nyu_depth_dir = abs_nyu_cand
            else:
                self.nyu_depth_dir = nyu_cand

        if not self.sample_image_dir:
            sample_cand = os.path.join(self.dataset_dir, "sample_image")
            abs_sample_cand = r"D:\workspace\AurorayAI\dataset\sample_image"
            if os.path.exists(sample_cand):
                self.sample_image_dir = sample_cand
            elif os.path.exists(abs_sample_cand):
                self.sample_image_dir = abs_sample_cand
            else:
                self.sample_image_dir = sample_cand

        self.ensure_dirs()

    @classmethod
    def parse_tolerance(cls, val, default=None):
        fallback = cls.default_bsds500_tolerance if default is None else default
        if val is None:
            return fallback
        if isinstance(val, (list, tuple)):
            return [int(x) for x in val]
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return fallback
            if "," in s:
                items = [int(x.strip()) for x in s.split(",") if x.strip()]
                return items if items else fallback
            return int(s)
        return int(val)

    @classmethod
    def _resolve_toml_path(cls, toml_path):
        if os.path.isabs(toml_path) or os.path.exists(toml_path):
            return toml_path
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        for cand in [
            os.path.join(pkg_dir, "..", toml_path),
            os.path.join(pkg_dir, "..", "..", toml_path),
        ]:
            cand_abs = os.path.abspath(cand)
            if os.path.exists(cand_abs):
                return cand_abs
        return toml_path

    def ensure_dirs(self):
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.space_dir, exist_ok=True)


def action_runner(toml_path=None, force_cpu=False):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            cfg_path = kwargs.pop("toml_path", None)
            if cfg_path is None:
                cfg_path = toml_path
            use_cpu = bool(kwargs.pop("force_cpu", force_cpu))
            config = SimpleConfig(toml_path=cfg_path)
            if use_cpu:
                config.device = torch.device("cpu")
            print("\n" + "=" * 65)
            print("    Auroray Boundary Filter System Initialized")
            print("=" * 65)
            print(f" • Config File         : {config.toml_path}")
            print(f" • Device              : {config.device}" + (" (forced CPU)" if use_cpu else ""))
            print(f" • Dataset Directory   : {config.dataset_dir}")
            print(f" • Log Directory       : {config.log_dir}")
            print(f" • Workspace Directory : {config.space_dir}")
            print(f" • BSDS500 MAT Dir     : {config.bsds500_mat_dir}")
            print(f" • BIPED Directory     : {config.biped_dir}")
            print(f" • NYU-DEPTH Directory : {config.nyu_depth_dir}")
            print(f" • Sample Image Dir    : {config.sample_image_dir}")
            print("=" * 65 + "\n")
            try:
                return func(config, *args, **kwargs)
            except KeyboardInterrupt:
                print("\n\n[Auroray] Interrupted by user.\n")

        return wrapper

    return decorator


def _normalize_max_samples(max_samples):
    if max_samples is None:
        return None
    val = int(max_samples)
    return val if val > 0 else None


def _build_evaluator_with_optional_limit(evaluator_cls, kwargs, max_samples):
    limit = _normalize_max_samples(max_samples)
    if limit is not None and "max_samples" in inspect.signature(evaluator_cls.__init__).parameters:
        kwargs["max_samples"] = limit
    return evaluator_cls(**kwargs), limit


def _run_evaluator_with_optional_limit(evaluator, methods, limit):
    eval_fn = evaluator.evaluate
    has_max_param = "max_samples" in inspect.signature(eval_fn).parameters
    if methods is None:
        return eval_fn(max_samples=limit) if (limit is not None and has_max_param) else eval_fn()
    return (
        eval_fn(methods=methods, max_samples=limit)
        if (limit is not None and has_max_param)
        else eval_fn(methods=methods)
    )


def _load_image_rgb_safe(path: str, max_width: int = 500) -> np.ndarray:
    fn = getattr(PatchPipelineVisualizer, "load_image_rgb", None)
    if callable(fn):
        arr = fn(path)
        arr_u8 = np.clip(np.asarray(arr, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr_u8, mode="RGB")
    else:
        pil_img = Image.open(path).convert("RGB")

    w, h = pil_img.size
    if max_width and w > max_width:
        new_w = int(max_width)
        new_h = max(1, int(h * (new_w / w)))
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    return np.asarray(pil_img, dtype=np.float32) / 255.0


def _load_output_map_safe(path: str) -> np.ndarray:
    fn = getattr(PatchPipelineVisualizer, "load_output_map", None)
    if callable(fn):
        return fn(path)
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    arr = plt.imread(path).astype(np.float32)
    return arr / 255.0 if arr.max() > 1.0 else arr


def _make_fallback_image_safe(h: int = 160, w: int = 240) -> np.ndarray:
    fn = getattr(PatchPipelineVisualizer, "make_synthetic_fallback_image", None)
    if callable(fn):
        return fn(h=h, w=w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = 0.55 + 0.20 * np.sin(xx * 0.04) * np.cos(yy * 0.04)
    return np.clip(np.stack([bg * 0.8, bg, bg * 1.1], axis=-1), 0.0, 1.0)


@action_runner()
def run_train_v1(config):
    filter_model = V1Filter(config)
    filter_model.train_model()


@action_runner()
def run_generate_synthetic_overview(config, output_paths=None, seed=42):
    overview = SyntheticOverviewGenerator(
        config=config,
        patch_size=16,
        stride=10,
        n_cols_per_png=10,
        n_pngs=2,
        seed=seed,
    )
    overview.save_overview_pngs(output_paths=output_paths)


@action_runner()
def run_visualize_patch_pipeline(
    config,
    input_path=None,
    output_map_path=None,
    out_path=None,
    patch_size=16,
    stride=8,
    seed=42,
):
    img_rgb = (
        _load_image_rgb_safe(input_path)
        if (input_path and os.path.exists(input_path))
        else _make_fallback_image_safe()
    )
    full_out = (
        _load_output_map_safe(output_map_path)
        if (output_map_path and os.path.exists(output_map_path))
        else None
    )
    if out_path is None:
        out_path = os.path.join(config.space_dir, "patch_pipeline_overview.png")

    v1_model = None
    if full_out is None:
        try:
            v1_model = V1Filter(config).load_pretrained()
            v1_model.eval()
        except Exception as e:
            print(f"[Auroray] Could not load pretrained V1Filter ({e}). Using fallback transform.")

    visualizer = PatchPipelineVisualizer(
        v1_model=v1_model,
        patch_size=patch_size,
        stride=stride,
        n_samples=10,
        seed=seed,
    )
    saved = visualizer.render(img_rgb=img_rgb, full_output=full_out, out_path=out_path)
    print(f"[Auroray] Saved patch pipeline visualization to: {saved}")
    return saved


@action_runner()
def run_visualizer_pipeline(config, target_files=None, dataset_dir=None):
    visualizer = BoundaryVisualizer(config)
    visualizer.visualize_sample_images(target_files=target_files, dataset_dir=dataset_dir)


@action_runner(force_cpu=True)
def run_visualizer_cpu_pipeline(config, target_files=None, dataset_dir=None):
    visualizer = BoundaryVisualizer(config)
    visualizer.visualize_sample_images(target_files=target_files, dataset_dir=dataset_dir)


@action_runner()
def run_visualizer_all_edges_pipeline(
    config,
    target_files=None,
    dataset_dir=None,
    enable_hed_pidinet=False,
):
    visualizer = BoundaryVisualizer(config, enable_hed_pidinet=enable_hed_pidinet)
    sig = inspect.signature(visualizer.visualize_all_edges)
    if "enable_hed_pidinet" in sig.parameters:
        visualizer.visualize_all_edges(
            target_files=target_files,
            dataset_dir=dataset_dir,
            enable_hed_pidinet=enable_hed_pidinet,
        )
    else:
        visualizer.visualize_all_edges(target_files=target_files, dataset_dir=dataset_dir)


@action_runner()
def run_bsds500_eval(config, splits=None, tolerance=None, methods=None, max_samples=None):
    target_splits = list(SimpleConfig.default_splits) if splits is None else list(splits)
    tol = SimpleConfig.parse_tolerance(tolerance, default=config.bsds500_tolerance)
    evaluator, limit = _build_evaluator_with_optional_limit(
        BSDS500Evaluator,
        {
            "config": config,
            "mat_root": config.bsds500_mat_dir,
            "img_root": config.bsds500_img_dir,
            "splits": target_splits,
            "tolerance": tol,
        },
        max_samples=max_samples,
    )
    return _run_evaluator_with_optional_limit(evaluator, methods=methods, limit=limit)


@action_runner()
def run_biped_eval(config, splits=None, tolerance=None, methods=None, max_samples=None):
    target_splits = list(SimpleConfig.default_biped_splits) if splits is None else list(splits)
    tol = SimpleConfig.parse_tolerance(tolerance, default=config.biped_tolerance)
    evaluator, limit = _build_evaluator_with_optional_limit(
        BIPEDEvaluator,
        {
            "config": config,
            "biped_root": config.biped_dir,
            "img_root": config.biped_img_dir,
            "gt_root": config.biped_gt_dir,
            "splits": target_splits,
            "tolerance": tol,
        },
        max_samples=max_samples,
    )
    return _run_evaluator_with_optional_limit(evaluator, methods=methods, limit=limit)


@action_runner()
def run_nyu_depth_eval(config, splits=None, tolerance=None, methods=None, max_samples=None):
    target_splits = (
        list(SimpleConfig.default_nyu_depth_splits) if splits is None else list(splits)
    )
    tol = SimpleConfig.parse_tolerance(tolerance, default=config.nyu_depth_tolerance)
    evaluator, limit = _build_evaluator_with_optional_limit(
        NYUDepthEvaluator,
        {
            "config": config,
            "nyu_depth_root": config.nyu_depth_dir,
            "img_root": config.nyu_depth_img_dir,
            "depth_root": config.nyu_depth_depth_dir,
            "splits": target_splits,
            "tolerance": tol,
        },
        max_samples=max_samples,
    )
    return _run_evaluator_with_optional_limit(evaluator, methods=methods, limit=limit)


@action_runner()
def run_sample_image_eval(
    config,
    sample_dir=None,
    gt_dir=None,
    tolerance=None,
    methods=None,
    max_samples=None,
    recursive=False,
    save_maps=False,
):
    tol = SimpleConfig.parse_tolerance(tolerance, default=config.sample_image_tolerance)
    if isinstance(tol, (list, tuple)):
        tol = tol[0] if tol else SimpleConfig.default_sample_image_tolerance
    evaluator, limit = _build_evaluator_with_optional_limit(
        SampleImageEvaluator,
        {
            "config": config,
            "sample_dir": sample_dir or config.sample_image_dir,
            "gt_dir": gt_dir or config.sample_image_gt_dir,
            "tolerance": tol,
            "recursive": recursive,
            "save_maps": save_maps,
        },
        max_samples=max_samples,
    )
    return _run_evaluator_with_optional_limit(evaluator, methods=methods, limit=limit)


@action_runner()
def run_speed_benchmark(
    config,
    splits=None,
    max_images=200,
    warmup_runs=2,
    repeats=5,
    devices=("cpu", "cuda"),
    methods=ALL_EVAL_METHODS,
):
    target_splits = list(SimpleConfig.default_splits) if splits is None else list(splits)
    evaluator = BSDS500Evaluator(
        config=config,
        mat_root=config.bsds500_mat_dir,
        img_root=config.bsds500_img_dir,
        splits=target_splits,
    )
    bench = ExecutionSpeedBenchmark(
        evaluator=evaluator,
        warmup_runs=warmup_runs,
        repeats=repeats,
    )
    report = bench.benchmark_dataset(
        max_images=max_images,
        devices=devices,
        methods=methods,
    )

    print("\n" + "=" * 95)
    print(
        f"Execution Speed Benchmark (N={report['num_images']} images, "
        f"repeats={repeats}, warmup={warmup_runs})"
    )
    print("=" * 95)
    for dev_name, dev_info in report["devices"].items():
        if not dev_info.get("available"):
            print(f"[{dev_name.upper()}] skipped: {dev_info.get('error')}")
            continue
        print(f"[{dev_name.upper()}]")
        for m, stats in dev_info["methods"].items():
            t = stats["total"]
            line = (
                f"  {m:10s} | mean: {t['mean_s']*1000:7.2f} ms | "
                f"median: {t['median_s']*1000:7.2f} ms | FPS: {t['fps']:6.2f}"
            )
            if "patch" in stats and "post" in stats:
                line += (
                    f" (patch: {stats['patch']['mean_s']*1000:.2f} ms, "
                    f"post: {stats['post']['mean_s']*1000:.2f} ms)"
                )
            print(line)
        print("-" * 95)
    print()
    return report


@action_runner()
def run_ui_extractor(config):
    import tkinter as tk

    print("--- [Auroray UI] Launching V1Extractor ---")
    root = tk.Tk()
    V1Extractor(root, config)
    root.mainloop()


@action_runner()
def run_init(config):
    if os.path.exists(config.space_dir):
        shutil.rmtree(config.space_dir)
    config.ensure_dirs()
    print(f"[Auroray] Workspace '{config.space_dir}' has been reset.")


def _split_csv(raw_text):
    if not raw_text:
        return []
    return [s.strip() for s in str(raw_text).split(",") if s.strip()]


def _parse_target_files(raw_text):
    if not raw_text:
        return None
    s = str(raw_text).strip()
    if not s or s.lower() == "all":
        return None
    return _split_csv(s)


def _list_dataset_choices(dataset_root):
    if not dataset_root or not os.path.isdir(dataset_root):
        return []
    return [
        d for d in sorted(os.listdir(dataset_root))
        if os.path.isdir(os.path.join(dataset_root, d))
    ]


def _prompt_visualizer_dataset():
    cfg = SimpleConfig()
    root = cfg.dataset_dir
    choices = _list_dataset_choices(root)
    if choices:
        print(f"Available datasets under [{root}]:")
        for idx, name in enumerate(choices, start=1):
            print(f"  [{idx}] {name}")
        prompt_text = f"Select dataset (1-{len(choices)}, name/subpath, or Enter for all [{root}]): "
    else:
        prompt_text = f"Enter dataset subpath or path (or Enter for [{root}]): "

    sys.stdout.flush()
    sel = input(prompt_text).strip()
    if not sel or sel.lower() in ("all", "dataset", "."):
        return None
    if sel.isdigit():
        num = int(sel)
        if 1 <= num <= len(choices):
            return choices[num - 1]
    return sel


def _prompt_visualizer_targets():
    while True:
        sys.stdout.flush()
        target_in = input("Enter 'all' or target filename(s) (comma-separated): ").strip()
        if not target_in:
            print("[INFO] Please enter 'all' or at least one filename.")
            continue
        return _parse_target_files(target_in)


def _prompt_patch_viz_options():
    cfg = SimpleConfig()
    default_out = os.path.join(cfg.space_dir, "patch_pipeline_overview.png")
    sys.stdout.flush()
    in_path = input("Enter input image path (or Enter for demo image): ").strip() or None
    sys.stdout.flush()
    map_path = input("Enter precomputed output map (.npy/.png, or Enter for auto): ").strip() or None
    sys.stdout.flush()
    out_path = input(f"Enter output PNG path (or Enter for {default_out}): ").strip() or None
    return in_path, map_path, out_path


def _prompt_bsds500_splits():
    default_split_label = ",".join(SimpleConfig.default_splits)
    split_in = input(
        f"Split [test/val/train/test_eval/all] (default={default_split_label}): "
    ).strip().lower()
    return _split_csv(split_in) if split_in else list(SimpleConfig.default_splits)


def _prompt_biped_splits():
    default_split_label = ",".join(SimpleConfig.default_biped_splits)
    split_in = input(
        f"Split [test/train/all] (default={default_split_label}): "
    ).strip().lower()
    return _split_csv(split_in) if split_in else list(SimpleConfig.default_biped_splits)


def _prompt_nyu_depth_splits():
    default_split_label = ",".join(SimpleConfig.default_nyu_depth_splits)
    split_in = input(
        f"Split [val/train/all] (default={default_split_label}): "
    ).strip().lower()
    return _split_csv(split_in) if split_in else list(SimpleConfig.default_nyu_depth_splits)


def _prompt_sample_image_options():
    cfg = SimpleConfig()
    default_dir = cfg.sample_image_dir
    sys.stdout.flush()
    dir_in = input(f"Sample image dir (default={default_dir}): ").strip()
    sample_dir = dir_in or default_dir

    sys.stdout.flush()
    rec_in = input("Include subdirectories recursively? [y/N]: ").strip().lower()
    recursive = rec_in in ("y", "yes", "1", "true")

    sys.stdout.flush()
    save_in = input("Save predicted edge maps as PNG? [y/N]: ").strip().lower()
    save_maps = save_in in ("y", "yes", "1", "true")

    max_samples = _prompt_eval_max_samples()
    return sample_dir, recursive, save_maps, max_samples


def _prompt_eval_max_samples():
    sys.stdout.flush()
    raw = input("Max samples (number, or Enter for all): ").strip().lower()
    if not raw or raw in ("all", "none"):
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        print("[INFO] Invalid number; evaluating all samples.")
        return None


def _prompt_speed_options():
    valid_devs = {"cpu", "cuda", "gpu"}
    while True:
        sys.stdout.flush()
        dev_in = input("Devices [cpu,cuda] (default=cpu,cuda): ").strip().lower()
        if not dev_in:
            devices = ("cpu", "cuda")
            break
        parsed = tuple(_split_csv(dev_in))
        if parsed and all(d in valid_devs for d in parsed):
            devices = parsed
            break
        print("[INFO] Invalid device. Enter 'cpu', 'cuda', or 'cpu,cuda' (or press Enter for default).")

    sys.stdout.flush()
    max_in = input("Max images (default=200): ").strip()
    max_images = int(max_in) if max_in.isdigit() else 200

    sys.stdout.flush()
    rep_in = input("Repeats per image (default=5): ").strip()
    repeats = max(1, int(rep_in)) if rep_in.isdigit() else 5

    return devices, max_images, repeats


def interactive_menu():
    while True:
        print("\n" + "═" * 65)
        print("    Auroray — Boundary Candidate Filter System")
        print("═" * 65)
        print(" [ Operations ]")
        print("    [1] Train V1Filter (Boundary Confidence)")
        print("    [g] Generate Synthetic Samples & 10-Pattern PNG")
        print("    [p] Visualize 16x16 Patch Pipeline (10 Samples + Full Output)")
        print("    [t] Run BoundaryVisualizer")
        print("    [td] Run BoundaryVisualizer (Include HED & PiDiNet)")
        print("    [ta] Run BoundaryVisualizer (V1 / Canny / Sobel / Laplacian)")
        print("    [tc] Run BoundaryVisualizer (CPU)")
        print("    [e1] Evaluate on BSDS500 (.mat)")
        print("    [ea1] Evaluate All on BSDS500 (V1 / Canny / Sobel / Laplacian / HED / PiDiNet)")
        print("    [e2] Evaluate on BIPED")
        print("    [ea2] Evaluate All on BIPED (V1 / Canny / Sobel / Laplacian)")
        print("    [e3] Evaluate on NYU-DEPTH")
        print("    [ea3] Evaluate All on NYU-DEPTH (V1 / Canny / Sobel / Laplacian)")
        print("    [e4] Evaluate on sample_image")
        print("    [ea4] Evaluate All on sample_image (V1 / Canny / Sobel / Laplacian / HED / PiDiNet)")
        print("    [s] Benchmark Speed (CPU / GPU per Method)")
        print("    [u] Launch V1Extractor UI")
        print("-" * 65)
        print(" [ Others ]")
        print("    [9] Initialize Workspace (Reset)")
        print("    [q] Quit")
        print("═" * 65)

        try:
            choice = input("Enter choice: ").strip().lower()
        except KeyboardInterrupt:
            print("\nExiting Auroray.")
            break

        if choice in ["q", "quit"]:
            print("Exiting Auroray.")
            break
        elif choice == "1":
            run_train_v1()
        elif choice == "g":
            run_generate_synthetic_overview()
        elif choice == "p":
            in_path, map_path, out_path = _prompt_patch_viz_options()
            run_visualize_patch_pipeline(
                input_path=in_path,
                output_map_path=map_path,
                out_path=out_path,
            )
        elif choice == "t":
            dataset_dir = _prompt_visualizer_dataset()
            target_files = _prompt_visualizer_targets()
            run_visualizer_pipeline(target_files=target_files, dataset_dir=dataset_dir)
        elif choice == "td":
            dataset_dir = _prompt_visualizer_dataset()
            target_files = _prompt_visualizer_targets()
            run_visualizer_all_edges_pipeline(
                target_files=target_files,
                dataset_dir=dataset_dir,
                enable_hed_pidinet=True,
            )
        elif choice == "ta":
            dataset_dir = _prompt_visualizer_dataset()
            target_files = _prompt_visualizer_targets()
            run_visualizer_all_edges_pipeline(
                target_files=target_files,
                dataset_dir=dataset_dir,
                enable_hed_pidinet=False,
            )
        elif choice == "tc":
            dataset_dir = _prompt_visualizer_dataset()
            target_files = _prompt_visualizer_targets()
            run_visualizer_cpu_pipeline(target_files=target_files, dataset_dir=dataset_dir)
        elif choice in ["e1", "e"]:
            splits = _prompt_bsds500_splits()
            max_samples = _prompt_eval_max_samples()
            run_bsds500_eval(splits=splits, methods=("v1", "canny"), max_samples=max_samples)
        elif choice in ["ea1", "ea"]:
            splits = _prompt_bsds500_splits()
            max_samples = _prompt_eval_max_samples()
            run_bsds500_eval(
                splits=splits,
                methods=ALL_EVAL_METHODS,
                max_samples=max_samples,
            )
        elif choice == "e2":
            splits = _prompt_biped_splits()
            max_samples = _prompt_eval_max_samples()
            run_biped_eval(splits=splits, methods=("v1", "canny"), max_samples=max_samples)
        elif choice == "ea2":
            splits = _prompt_biped_splits()
            max_samples = _prompt_eval_max_samples()
            run_biped_eval(
                splits=splits,
                methods=("v1", "canny", "sobel", "laplacian"),
                max_samples=max_samples,
            )
        elif choice == "e3":
            splits = _prompt_nyu_depth_splits()
            max_samples = _prompt_eval_max_samples()
            run_nyu_depth_eval(splits=splits, methods=("v1", "canny"), max_samples=max_samples)
        elif choice == "ea3":
            splits = _prompt_nyu_depth_splits()
            max_samples = _prompt_eval_max_samples()
            run_nyu_depth_eval(
                splits=splits,
                methods=("v1", "canny", "sobel", "laplacian"),
                max_samples=max_samples,
            )
        elif choice == "e4":
            sample_dir, recursive, save_maps, max_samples = _prompt_sample_image_options()
            run_sample_image_eval(
                sample_dir=sample_dir,
                methods=("v1", "canny"),
                max_samples=max_samples,
                recursive=recursive,
                save_maps=save_maps,
            )
        elif choice == "ea4":
            sample_dir, recursive, save_maps, max_samples = _prompt_sample_image_options()
            run_sample_image_eval(
                sample_dir=sample_dir,
                methods=ALL_EVAL_METHODS,
                max_samples=max_samples,
                recursive=recursive,
                save_maps=save_maps,
            )
        elif choice == "s":
            splits = _prompt_bsds500_splits()
            devices, max_images, repeats = _prompt_speed_options()
            run_speed_benchmark(
                splits=splits,
                max_images=max_images,
                repeats=repeats,
                devices=devices,
                methods=ALL_EVAL_METHODS,
            )
        elif choice == "u":
            run_ui_extractor()
        elif choice in ["9", "99"]:
            confirm = input("Initialize Auroray workspace? (y/n): ").strip().lower()
            if confirm == "y":
                run_init()
        else:
            print("[ERROR] Invalid choice.")


def cli():
    parser = argparse.ArgumentParser(description="Auroray Boundary Candidate Filter CLI")
    parser.add_argument("action", nargs="?", help="Action to run (omit to open menu)")
    parser.add_argument("--config", default=SimpleConfig.default_toml_path, help="Path to app.toml")
    parser.add_argument("--split", default=",".join(SimpleConfig.default_splits), help="Dataset split(s)")
    parser.add_argument("--max-samples", dest="max_samples", type=int, default=None, help="Max samples to evaluate")
    args = parser.parse_args()

    action = args.action.lower() if args.action else ""

    if action in ["train", "train-v1", "1"]:
        run_train_v1(toml_path=args.config)
    elif action in ["gen-samples", "g"]:
        run_generate_synthetic_overview(toml_path=args.config)
    elif action in ["patch-viz", "p"]:
        run_visualize_patch_pipeline(toml_path=args.config)
    elif action in ["visual", "t"]:
        run_visualizer_pipeline(toml_path=args.config)
    elif action in ["visual-dl", "td"]:
        run_visualizer_all_edges_pipeline(enable_hed_pidinet=True, toml_path=args.config)
    elif action in ["visual-all", "ta"]:
        run_visualizer_all_edges_pipeline(enable_hed_pidinet=False, toml_path=args.config)
    elif action in ["visual-cpu", "tc"]:
        run_visualizer_cpu_pipeline(toml_path=args.config)
    elif action in ["eval", "bsds500", "e1", "e"]:
        splits = _split_csv(args.split) or list(SimpleConfig.default_splits)
        run_bsds500_eval(
            splits=splits,
            methods=("v1", "canny"),
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["eval-all", "ea1", "ea"]:
        splits = _split_csv(args.split) or list(SimpleConfig.default_splits)
        run_bsds500_eval(
            splits=splits,
            methods=ALL_EVAL_METHODS,
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["biped", "e2"]:
        splits = _split_csv(args.split) or list(SimpleConfig.default_biped_splits)
        run_biped_eval(
            splits=splits,
            methods=("v1", "canny"),
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["biped-all", "ea2"]:
        splits = _split_csv(args.split) or list(SimpleConfig.default_biped_splits)
        run_biped_eval(
            splits=splits,
            methods=("v1", "canny", "sobel", "laplacian"),
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["nyu-depth", "e3"]:
        splits = _split_csv(args.split) or list(SimpleConfig.default_nyu_depth_splits)
        run_nyu_depth_eval(
            splits=splits,
            methods=("v1", "canny"),
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["nyu-depth-all", "ea3"]:
        splits = _split_csv(args.split) or list(SimpleConfig.default_nyu_depth_splits)
        run_nyu_depth_eval(
            splits=splits,
            methods=("v1", "canny", "sobel", "laplacian"),
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["sample-image", "e4"]:
        run_sample_image_eval(
            methods=("v1", "canny"),
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["sample-image-all", "ea4"]:
        run_sample_image_eval(
            methods=ALL_EVAL_METHODS,
            max_samples=args.max_samples,
            toml_path=args.config,
        )
    elif action in ["speed", "s"]:
        splits = _split_csv(args.split) or list(SimpleConfig.default_splits)
        run_speed_benchmark(
            splits=splits,
            max_images=args.max_samples or 20,
            methods=ALL_EVAL_METHODS,
            toml_path=args.config,
        )
    elif action in ["ui", "u"]:
        run_ui_extractor(toml_path=args.config)
    elif action in ["init", "9", "99"]:
        run_init(toml_path=args.config)
    else:
        interactive_menu()


if __name__ == "__main__":
    cli()
