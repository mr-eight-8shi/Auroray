import copy
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .v1_filter_data_generator import V1TrainingDataGenerator


class V1Filter(nn.Module):
    """Lightweight CNN baseline + 1px horizontal/vertical connectivity loss."""

    def __init__(
        self,
        config=None,
        patch_size=16,
        default_stride=5,
        center_box_size=10,
        filter_name="v1_filter",
        hid_ch=24,
        num_layers=3,
        default_conn_weight=0.5,
        infer_batch_size=8192,
        default_epochs=30,
        default_batch_size=2048,
        default_num_samples=350000,
        default_val_samples=30000,
        default_patience=5,
        default_pos_weight=1.0,
        default_lr=1e-3,
        default_weight_decay=1e-4,
        default_num_workers=2,
        default_force_regenerate=False,
        train_seed=1001,
        val_seed=20260401,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.default_stride = max(1, int(default_stride))
        self.center_box_size = max(1, min(int(center_box_size), self.patch_size))
        self.filter_name = filter_name
        self.hid_ch = int(hid_ch)
        self.num_layers = max(1, int(num_layers))
        self.default_conn_weight = float(default_conn_weight)
        self.infer_batch_size = max(1, int(infer_batch_size))

        self.default_epochs = int(default_epochs)
        self.default_batch_size = int(default_batch_size)
        self.default_num_samples = int(default_num_samples)
        self.default_val_samples = int(default_val_samples)
        self.default_patience = int(default_patience)
        self.default_pos_weight = float(default_pos_weight)
        self.default_lr = float(default_lr)
        self.default_weight_decay = float(default_weight_decay)
        self.default_num_workers = max(0, int(default_num_workers))
        self.default_force_regenerate = bool(default_force_regenerate)
        self.train_seed = int(train_seed)
        self.val_seed = int(val_seed)

        if config is not None:
            self.device = getattr(
                config, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu")
            )
            self.space_dir = getattr(config, "space_dir", "./")
            self.logger = getattr(config, "logger", None)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.space_dir = "./"
            self.logger = None

        self.model_dir = os.path.join(self.space_dir, "models")
        os.makedirs(self.model_dir, exist_ok=True)
        self.model_path = os.path.join(
            self.model_dir, f"{self.filter_name}.pth"
        )

        self.cache_dir = os.path.join(self.space_dir, "cache", self.filter_name)
        os.makedirs(self.cache_dir, exist_ok=True)

        ps = self.patch_size
        self.patch_dim = ps * ps * 3
        self.output_dim = ps * ps

        layers = [
            nn.Conv2d(3, self.hid_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(self.num_layers - 1):
            layers.append(nn.Conv2d(self.hid_ch, self.hid_ch, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(self.hid_ch, 1, kernel_size=1))
        self.net = nn.Sequential(*layers)

        total_params = sum(p.numel() for p in self.parameters())
        self._log(
            f"[V1Filter-SimpleConn1px] params={total_params:,}, ch={self.hid_ch}, "
            f"layers={self.num_layers}, conn_weight={self.default_conn_weight}"
        )

    def _log(self, msg):
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)

    def save(self):
        torch.save(self.state_dict(), self.model_path)

    def load_pretrained(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        state = torch.load(self.model_path, map_location=self.device)
        self.load_state_dict(
            state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
        )
        self.to(self.device)
        self.eval()
        return self

    def forward(self, combined_features):
        b = combined_features.shape[0]
        ps = self.patch_size
        x_2d = combined_features[:, : self.patch_dim].view(b, 3, ps, ps)
        return self.net(x_2d).flatten(1)

    def predict_proba(self, combined_features):
        return torch.sigmoid(self.forward(combined_features))

    def predict_proba_grid(self, combined_features):
        ps = self.patch_size
        return self.predict_proba(combined_features).view(-1, ps, ps)

    def _center_box_bounds(self):
        ps = self.patch_size
        cb = max(1, min(self.center_box_size, ps))
        y0 = (ps - cb) // 2
        x0 = (ps - cb) // 2
        return y0, y0 + cb, x0, x0 + cb, cb

    @staticmethod
    def _pil_to_hsv01(pil_img):
        img_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        return img_hsv.astype(np.float32) * (1.0 / 255.0)

    def _compute_patch_features_np(self, patch_hsv):
        patch_hsv = np.clip(patch_hsv, 0.0, 1.0).astype(np.float32)
        return np.transpose(patch_hsv, (2, 0, 1)).reshape(-1)

    def _generate_training_data(self, num_samples, seed=None, split_tag=""):
        gen = V1TrainingDataGenerator(
            patch_size=self.patch_size,
            stride=self.default_stride,
            cache_dir=self.cache_dir,
            preview_dir=self.model_dir,
            force_regenerate=self.default_force_regenerate,
        )
        return gen.generate_training_data(
            num_samples=num_samples,
            compute_features_func=self._compute_patch_features_np,
            log_func=self._log,
            seed=seed,
            split_tag=split_tag,
        )

    @staticmethod
    def _pair_conn_bce(p_a, p_b, t_a, t_b):
        pred_pair = torch.clamp(p_a * p_b, 1e-6, 1.0 - 1e-6)
        gt_pair = torch.clamp(t_a * t_b, 0.0, 1.0)
        return F.binary_cross_entropy(pred_pair, gt_pair)

    def _compute_batch_loss(self, logits, b_target):
        ps = self.patch_size
        y0, y1, x0, x1, cb = self._center_box_bounds()
        pred_box = logits.view(-1, ps, ps)[:, y0:y1, x0:x1].flatten(1)
        tgt_box = b_target.view(-1, ps, ps)[:, y0:y1, x0:x1].flatten(1)

        pos_w = torch.tensor(
            [self.default_pos_weight], device=logits.device, dtype=logits.dtype
        )
        loss_bce = F.binary_cross_entropy_with_logits(pred_box, tgt_box, pos_weight=pos_w)

        if cb >= 2 and self.default_conn_weight > 0.0:
            p2 = torch.sigmoid(pred_box.float()).view(-1, 1, cb, cb)
            t2 = (tgt_box.float() > 0.5).float().view(-1, 1, cb, cb)
            with torch.amp.autocast("cuda", enabled=False):
                c_v1 = self._pair_conn_bce(
                    p2[:, :, 1:, :], p2[:, :, :-1, :], t2[:, :, 1:, :], t2[:, :, :-1, :]
                )
                c_h1 = self._pair_conn_bce(
                    p2[:, :, :, 1:], p2[:, :, :, :-1], t2[:, :, :, 1:], t2[:, :, :, :-1]
                )
                loss_conn_1px = 0.5 * (c_v1 + c_h1)
            total_loss = loss_bce.float() + self.default_conn_weight * loss_conn_1px
            return total_loss.to(logits.dtype)

        return loss_bce

    def patch_filter_all(self, pil_img):
        ps = self.patch_size
        st = self.default_stride
        y0, y1, x0, x1, cb = self._center_box_bounds()

        img_hsv = self._pil_to_hsv01(pil_img)
        H, W, _ = img_hsv.shape
        device = self.device
        use_amp = device.type == "cuda"

        hsv_t = torch.from_numpy(img_hsv).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

        n_rows = max(1, ((max(1, H) - cb + st - 1) // st) + 1)
        n_cols = max(1, ((max(1, W) - cb + st - 1) // st) + 1)
        out_h = (n_rows - 1) * st + cb
        out_w = (n_cols - 1) * st + cb

        pad_left, pad_top = x0, y0
        pad_right = max((out_w - W) + (ps - x1), ((n_cols - 1) * st + ps) - (W + pad_left))
        pad_bottom = max((out_h - H) + (ps - y1), ((n_rows - 1) * st + ps) - (H + pad_top))
        padded = F.pad(hsv_t, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")

        if self.training:
            self.eval()

        patches = F.unfold(padded, kernel_size=ps, stride=st).squeeze(0).transpose(0, 1)
        n_patches = patches.shape[0]
        preds_list = []

        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=use_amp):
            for i in range(0, n_patches, self.infer_batch_size):
                b_2d = patches[i : i + self.infer_batch_size].view(-1, 3, ps, ps)
                p_grid = torch.sigmoid(self.net(b_2d))[:, :, y0:y1, x0:x1].flatten(1)
                preds_list.append(p_grid)

            preds_center = torch.cat(preds_list, dim=0).transpose(0, 1).unsqueeze(0).float()
            ones_col = torch.ones_like(preds_center)
            prob_acc = F.fold(preds_center, output_size=(out_h, out_w), kernel_size=cb, stride=st)
            cnt_acc = F.fold(ones_col, output_size=(out_h, out_w), kernel_size=cb, stride=st)
            avg_map = (prob_acc / torch.clamp(cnt_acc, min=1.0)).squeeze(0).squeeze(0)

        return avg_map[:H, :W].cpu().numpy().astype(np.float32)

    def train_model(self):
        self.to(self.device)
        X_train, y_train = self._generate_training_data(
            self.default_num_samples, seed=self.train_seed, split_tag="train"
        )
        X_val, y_val = self._generate_training_data(
            self.default_val_samples, seed=self.val_seed, split_tag="val"
        )

        use_cuda = self.device.type == "cuda"
        loader_kwargs = {
            "num_workers": self.default_num_workers,
            "pin_memory": use_cuda,
            "persistent_workers": self.default_num_workers > 0,
        }

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
            batch_size=self.default_batch_size,
            shuffle=True,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
            batch_size=self.default_batch_size,
            shuffle=False,
            **loader_kwargs,
        )

        optimizer = optim.AdamW(
            self.parameters(), lr=self.default_lr, weight_decay=self.default_weight_decay
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        best_loss = float("inf")
        best_state = copy.deepcopy(self.state_dict())
        wait = 0

        for epoch in range(self.default_epochs):
            self.train()
            tr_loss = 0.0
            for bx, by in tqdm(
                train_loader, desc=f"Epoch {epoch+1}/{self.default_epochs}", leave=False
            ):
                bx = bx.to(self.device, non_blocking=use_cuda)
                by = by[:, : self.output_dim].to(self.device, non_blocking=use_cuda)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    loss = self._compute_batch_loss(self(bx), by)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item()) * bx.size(0)
            tr_loss /= len(train_loader.dataset)

            self.eval()
            va_loss = 0.0
            with torch.inference_mode():
                for bx, by in val_loader:
                    bx = bx.to(self.device, non_blocking=use_cuda)
                    by = by[:, : self.output_dim].to(self.device, non_blocking=use_cuda)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        b_loss = self._compute_batch_loss(self(bx), by)
                    va_loss += float(b_loss.item()) * bx.size(0)
            va_loss /= len(val_loader.dataset)

            self._log(f"Epoch {epoch+1}: train={tr_loss:.5f}, val={va_loss:.5f}")
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = copy.deepcopy(self.state_dict())
                wait = 0
                self.save()
            else:
                wait += 1
                if wait >= self.default_patience:
                    break

        self.load_state_dict(best_state)
        self.save()