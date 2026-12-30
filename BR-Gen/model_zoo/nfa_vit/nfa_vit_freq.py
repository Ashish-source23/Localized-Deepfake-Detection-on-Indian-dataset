"""NFA-ViT + trainable frequency branch (concat fusion), numerically safe version.

Same architecture as NFA_ViT(use_freq_branch=true, fusion=concat), described in
frequency_branch.md section 3: per-tile FFT/DCT/Haar map -> SegFormer-b0 -> at each stage
image_i += Conv1x1([noise_i ; freq_i]), with the 1x1 convs starting at zero. Same parameters,
initialisation and state_dict keys; only the number format of the forward pass differs.

The fp16 version diverged to NaN in both full runs (jobs 2055, 2335). Precision here, in training:
  noise extractor + noise branch : the caller's autocast (fp16), no gradient -> baseline masks
  frequency encoder + fusion     : float32
  image branch + decoders        : bfloat16 (same range as float32, so no overflow at 65,504)
Without autocast (validation, test.py) everything runs in float32, as for the baseline.

Train with train_freq.py, which also replaces the fp16 loss scaler.
"""
import torch
import torch.nn.functional as F

from IMDLBenCo.registry import MODELS

from .nfa_vit import NFA_ViT


@MODELS.register_module()
class NFA_ViT_Freq(NFA_ViT):
    def __init__(
        self,
        np_pretrain_weights: str = None,
        seg_b0_pretrain_weights: str = None,
        seg_b2_pretrain_weights: str = None,
        freq_type: str = "fft",           # fft | dct | haar
        freq_block: int = 8,              # tile size for fft/dct; 0 = whole-image transform
    ):
        super().__init__(np_pretrain_weights, seg_b0_pretrain_weights, seg_b2_pretrain_weights,
                         use_freq_branch="true", freq_type=freq_type, freq_block=freq_block,
                         fusion="concat")

    def _fuse(self, stage, x, noise_feat, freq_feat):
        with torch.autocast(x.device.type, enabled=False):
            return self.freq_fusion(stage, x.float(), noise_feat.float(), freq_feat)

    def forward(self, image, mask, label, *args, **kwargs):
        dev = image.device.type
        amp = torch.is_autocast_enabled() if dev == "cuda" else torch.is_autocast_enabled(dev)

        # The noise path never receives a gradient in the baseline either; no_grad saves its graph.
        with torch.no_grad():
            noise_features, noise_masks = self.noise_backbone(self.noise_extractor(image))

        with torch.autocast(dev, enabled=False):
            freq_features, _ = self.freq_backbone(self.freq_transform(image))

        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            image_features = self.image_backbone(
                image, noise_masks,
                inject=lambda s, x: self._fuse(s, x, noise_features[s], freq_features[s]))
            pred_mask = self.seg_decoder(image_features)
            pred = self.cls_decoder(image_features[-1])

        with torch.autocast(dev, enabled=False):
            pred_mask = F.interpolate(pred_mask.float(), size=image.shape[2:], mode="bilinear",
                                      align_corners=False)
            pred = pred.float()
            seg_loss = self.seg_loss(pred_mask, mask.float())
            cls_loss = self.cls_loss(pred, label.unsqueeze(-1).float())
            loss = seg_loss + 0.5 * cls_loss
            pred_mask = torch.sigmoid(pred_mask)
            pred_label = torch.sigmoid(pred).squeeze(-1)

        return {
            "backward_loss": loss,
            "pred_mask": pred_mask,
            "pred_label": pred_label,
            "visual_loss": {
                "predict_loss": loss,
                "predict_mask_loss": seg_loss,
                "predict_label_loss": cls_loss,
            },
            "visual_image": {"pred_mask": pred_mask},
        }
