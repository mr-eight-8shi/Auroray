import os
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk, ImageDraw, ImageGrab
import numpy as np
import torch
import torch.nn.functional as F
from ..core import BoundaryBuilder, V1Filter


class V1Extractor:
    """GUI for overlaying V1Filter boundary predictions onto a captured screen region."""

    _instance = None

    def __init__(self, root, config):
        V1Extractor._instance = self
        self.root = root
        self.root.title("V1Extractor - V1Filter Boundary Overlay")
        self.config = config

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.device = getattr(
            config, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"[V1Extractor] Using device: {self.device}")

        self.patch_size = getattr(config, "patch_size", 9)
        self.space_dir = getattr(config, "space_dir", "./")
        self.model_dir = os.path.join(self.space_dir, "models")
        self.line_color = (255, 50, 50)

        self.boundary_builder = BoundaryBuilder()
        self.edge_thresh = self.boundary_builder.edge_thresh
        self.v1_model = self._load_v1_model()

        self.current_size = 200
        self._resize_timer = None
        self._is_moving = False
        self.tk_img = None

        self._build_ui()
        self.root.after(100, self._update_extraction)

    def _load_v1_model(self):
        print("[V1Extractor] Loading V1Filter model...")
        model = None

        if hasattr(V1Filter, "load_pretrained"):
            try:
                model = V1Filter.load_pretrained(space_dir=self.space_dir, device=self.device)
            except Exception as e:
                print(f"load_pretrained fallback: {e}")

        if model is None:
            model = V1Filter(self.config)
            boundary_path = os.path.join(self.model_dir, "boundary_filter.pth")
            if os.path.exists(boundary_path):
                try:
                    state = torch.load(boundary_path, map_location=self.device, weights_only=True)
                except Exception:
                    state = torch.load(boundary_path, map_location=self.device)
                model.load_state_dict(state)

        model = model.to(self.device)
        model.eval()
        print("[V1Extractor] V1Filter ready.")
        return model

    def _on_close(self):
        V1Extractor._instance = None
        self.root.destroy()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.max_canvas_size = 500
        self.canvas = tk.Canvas(
            main_frame,
            width=self.max_canvas_size,
            height=self.max_canvas_size,
            bg="white",
            highlightthickness=1,
            highlightbackground="navy",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        ctrl_frame = ttk.Frame(main_frame)
        ctrl_frame.pack(fill=tk.X, pady=(8, 0))

        ttk.Label(ctrl_frame, text="Size:").pack(side=tk.LEFT, padx=(0, 4))
        self.size_var = tk.StringVar(value=str(self.current_size))

        size_cb = ttk.Combobox(
            ctrl_frame,
            textvariable=self.size_var,
            values=[str(s) for s in range(100, 501, 50)],
            width=8,
            state="readonly",
        )
        size_cb.pack(side=tk.LEFT, padx=4)
        size_cb.bind("<<ComboboxSelected>>", self._on_size_changed)

        ttk.Label(ctrl_frame, text="Thresh:").pack(side=tk.LEFT, padx=(12, 4))
        self.thresh_var = tk.StringVar(value=f"{self.edge_thresh:.2f}")
        thresh_entry = ttk.Entry(ctrl_frame, textvariable=self.thresh_var, width=6)
        thresh_entry.pack(side=tk.LEFT, padx=4)
        thresh_entry.bind("<Return>", lambda e: self._update_extraction())

        ttk.Button(
            ctrl_frame,
            text="Recapture & Draw (F5)",
            command=self._update_extraction,
        ).pack(side=tk.LEFT, padx=10)

        self.root.bind("<F5>", lambda e: self._update_extraction())
        self.root.bind("<space>", lambda e: self._update_extraction())
        self.root.bind("<Configure>", self._on_window_configure)

    def _on_window_configure(self, event):
        if event.widget == self.root:
            self._is_moving = True
            self._update_fast_preview()

            if self._resize_timer is not None:
                self.root.after_cancel(self._resize_timer)
            self._resize_timer = self.root.after(300, self._on_motion_stopped)

    def _on_motion_stopped(self):
        self._is_moving = False
        self._update_extraction()

    def _on_size_changed(self, event=None):
        try:
            self.current_size = int(self.size_var.get())
            self._update_extraction()
        except ValueError:
            pass

    def _get_threshold(self):
        try:
            val = float(self.thresh_var.get())
            return float(np.clip(val, 0.0, 1.0))
        except ValueError:
            return float(self.edge_thresh)

    def _set_canvas_image(self, pil_img):
        try:
            new_tk_img = ImageTk.PhotoImage(pil_img)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor=tk.NW, image=new_tk_img)
            self.tk_img = new_tk_img
        except Exception as e:
            print(f"Canvas image update warning: {e}")

    def _grab_background(self):
        self.root.update_idletasks()
        x = self.root.winfo_rootx() + self.canvas.winfo_x()
        y = self.root.winfo_rooty() + self.canvas.winfo_y()
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()

        if w <= 1 or h <= 1:
            return None

        try:
            self.root.attributes("-alpha", 0.0)
            self.root.update_idletasks()
            raw_bg_img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        except Exception:
            raw_bg_img = Image.new(
                "RGB", (self.max_canvas_size, self.max_canvas_size), color=(255, 255, 255)
            )
        finally:
            if self.root.winfo_exists():
                self.root.attributes("-alpha", 1.0)

        return raw_bg_img.resize(
            (self.max_canvas_size, self.max_canvas_size), Image.Resampling.BILINEAR
        ).convert("RGB")

    def _update_fast_preview(self):
        try:
            if not self.root.winfo_exists():
                return
            full_img = self._grab_background()
            if full_img is None:
                return

            sz = self.max_canvas_size
            cx, cy = sz / 2.0, sz / 2.0
            half_box = self.current_size / 2.0

            draw_img = full_img.copy()
            draw = ImageDraw.Draw(draw_img)
            draw.rectangle(
                [cx - half_box, cy - half_box, cx + half_box, cy + half_box],
                outline="#1a365d",
                width=2,
            )
            self._set_canvas_image(draw_img)
        except Exception:
            pass

    def _predict_confidence_map(self, cropped_pil):
        if hasattr(self.v1_model, "patch_filter_all"):
            conf = self.v1_model.patch_filter_all(cropped_pil)
            return np.asarray(conf, dtype=np.float32)

        W, H = cropped_pil.size
        tensor_img = (
            torch.tensor(np.array(cropped_pil, dtype=np.float32) / 255.0, dtype=torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        ps = self.patch_size
        pad = ps // 2
        padded = F.pad(tensor_img, (pad, pad, pad, pad), mode="replicate")
        unfolded = F.unfold(padded, kernel_size=ps)
        L = unfolded.shape[2]
        patches = unfolded.view(1, 3, ps, ps, L).permute(0, 4, 1, 2, 3).squeeze(0)

        preds = []
        batch_size = 4096
        with torch.no_grad():
            for i in range(0, L, batch_size):
                out = self.v1_model(patches[i : i + batch_size])
                if isinstance(out, (tuple, list)):
                    out = out[0]
                preds.append(out.view(-1))

        conf_flat = torch.cat(preds, dim=0)[: H * W]
        return conf_flat.view(H, W).detach().cpu().numpy()

    def _update_extraction(self):
        if self._is_moving:
            return

        try:
            if not self.root.winfo_exists():
                return

            full_img = self._grab_background()
            if full_img is None:
                return

            sz = self.max_canvas_size
            cx, cy = sz / 2.0, sz / 2.0
            half_box = self.current_size / 2.0

            x1 = int(max(0, cx - half_box))
            y1 = int(max(0, cy - half_box))
            x2 = int(min(sz, cx + half_box))
            y2 = int(min(sz, cy + half_box))

            cropped_pil = full_img.crop((x1, y1, x2, y2))
            if cropped_pil.width <= 0 or cropped_pil.height <= 0:
                return

            confidence_map = self._predict_confidence_map(cropped_pil)
            self.boundary_builder.edge_thresh = self._get_threshold()
            edge_mask = self.boundary_builder.build_v1_mask(confidence_map) > 0

            overlay_np = np.array(cropped_pil, dtype=np.uint8).copy()
            if overlay_np.shape[:2] == edge_mask.shape and np.any(edge_mask):
                overlay_np[edge_mask] = self.line_color

            overlay_pil = Image.fromarray(overlay_np)

            final_display_img = full_img.copy()
            final_display_img.paste(overlay_pil, (x1, y1))

            draw_guide = ImageDraw.Draw(final_display_img)
            draw_guide.rectangle([x1, y1, x2, y2], outline="#1a365d", width=2)

            self._set_canvas_image(final_display_img)

        except Exception as e:
            print(f"Error in _update_extraction: {e}")