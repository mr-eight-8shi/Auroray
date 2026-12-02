import cv2
import numpy as np


class BoundaryBuilder:
    """Shared boundary mask builder for V1Filter, Canny, and their union."""

    def __init__(
        self,
        edge_thresh=0.50,
        use_dynamic_thresh=False,
        dynamic_quantile=0.88,
        min_dynamic_thresh=0.45,
        open_iter=0,
        close_iter=0,
        min_area=0,
        dilate_iter=0,
        thin_edges=False,
        thick_dilate_iter=2,
        canny_thresh1=50,
        canny_thresh2=150,
        patch_size=16,
        stride=10,
    ):
        self.edge_thresh = float(edge_thresh)
        self.use_dynamic_thresh = bool(use_dynamic_thresh)
        self.dynamic_quantile = float(dynamic_quantile)
        self.min_dynamic_thresh = float(min_dynamic_thresh)
        self.open_iter = max(0, int(open_iter))
        self.close_iter = max(0, int(close_iter))
        self.min_area = max(0, int(min_area))
        self.dilate_iter = max(0, int(dilate_iter))
        self.thin_edges = bool(thin_edges)
        self.thick_dilate_iter = max(1, int(thick_dilate_iter))
        self.canny_thresh1 = int(canny_thresh1)
        self.canny_thresh2 = int(canny_thresh2)
        self.patch_size = int(patch_size)
        self.stride = max(1, int(stride))

    def compute_threshold(self, confidence_map):
        if not self.use_dynamic_thresh:
            return self.edge_thresh

        flat = np.asarray(confidence_map).ravel()
        if flat.size == 0:
            return self.edge_thresh

        q_thresh = float(np.quantile(flat, self.dynamic_quantile))
        return max(q_thresh, self.min_dynamic_thresh)

    @staticmethod
    def thin_binary_mask(bin_mask):
        return (np.asarray(bin_mask) > 0).astype(np.uint8)

    def _postprocess_mask(self, raw_bin):
        return (np.asarray(raw_bin) > 0).astype(np.uint8)

    def build_thick_mask(self, bin_mask):
        """Return the binary mask as-is without dilation or infill."""
        return (np.asarray(bin_mask) > 0).astype(np.uint8)

    def build_v1_mask(self, confidence_map):
        thresh = self.compute_threshold(confidence_map)
        return (np.asarray(confidence_map) >= thresh).astype(np.uint8)

    def build_canny_mask(self, img_uint8):
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, threshold1=self.canny_thresh1, threshold2=self.canny_thresh2)
        return (edges > 0).astype(np.uint8)

    def build_union_mask(self, v1_mask, canny_mask):
        return np.logical_or(np.asarray(v1_mask) > 0, np.asarray(canny_mask) > 0).astype(np.uint8)

    def build_all(self, v1_model, pil_img, img_uint8=None):
        if img_uint8 is None:
            img_uint8 = np.array(pil_img.convert("RGB"), dtype=np.uint8)

        conf_map = v1_model.patch_filter_all(pil_img)
        v1_bin = self.build_v1_mask(conf_map)
        canny_bin = self.build_canny_mask(img_uint8)
        union_bin = self.build_union_mask(v1_bin, canny_bin)

        return {
            "confidence_map": conf_map,
            "v1_bin": v1_bin,
            "canny_bin": canny_bin,
            "union_bin": union_bin,
        }