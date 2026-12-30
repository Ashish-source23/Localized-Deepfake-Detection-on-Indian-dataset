import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_

from IMDLBenCo.registry import MODELS

import sys
sys.path.append('.')

from .DnCNN import DnCNN
from .noisebackbone_segformer_b0 import MixVisionTransformer_b0
from .imagebackbone_segformer_b2 import MixVisionTransformer_b2
from .decoderhead import Multiple
from .freq_branch import (FrequencyTransform, FreqFusionInject, MixVisionTransformer_b2_Inject,
                          as_bool, FREQ_TYPES, FUSIONS)


@MODELS.register_module()
class NFA_ViT(nn.Module):
    def __init__(
        self,
        np_pretrain_weights: str = None,
        seg_b0_pretrain_weights: str = None,
        seg_b2_pretrain_weights: str = None,
        # ---- frequency-branch ablation (off = the reproduced baseline, unchanged) ----
        use_freq_branch: str = "false",   # true | false
        freq_type: str = "fft",           # fft | dct | haar
        freq_block: int = 8,              # tile size for fft/dct; 0 = whole-image transform
        fusion: str = "naa",              # naa | concat
    ):
        super().__init__()
        self.use_freq_branch = as_bool(use_freq_branch)
        if self.use_freq_branch:
            if fusion not in FUSIONS:
                raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
            if freq_type not in FREQ_TYPES:
                raise ValueError(f"freq_type must be one of {FREQ_TYPES}, got {freq_type!r}")
        self.freq_type, self.freq_block, self.fusion = freq_type, int(freq_block), fusion
        self.noise_extractor = DnCNN(
            nplanes_in = 3,
            nplanes_out = 1,
            features = 64,
            kernel = 3,
            depth = 17,
            activation = 'relu',
            lastact = 'linear',
            residual = True,
            bn = True,            
        )
        
        self.noise_backbone = MixVisionTransformer_b0(in_chans = 1, sparse_ratio = 0.25)
        
        # The _Inject subclass has identical parameters and init; it only adds a per-stage hook.
        ImageBackbone = MixVisionTransformer_b2_Inject if self.use_freq_branch else MixVisionTransformer_b2
        self.image_backbone = ImageBackbone(in_chans = 3, sparse_rate = 2)
        
        self.cls_decoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1)
        )
        
        self.seg_decoder = Multiple()
        # self.seg_decoder = SegFormerHead(num_classes=1, in_channels=[64, 128, 320, 512], embedding_dim=768, dropout_ratio=0.1)
        
        
        self.seg_loss = nn.BCEWithLogitsLoss()
        self.cls_loss = nn.BCEWithLogitsLoss()
        
        self.apply(self._init_weights)
        
        ######################################################### np Load
        assert np_pretrain_weights is not None, "np_pretrain_weights is required"
        self.noise_extractor.layers.load_state_dict(torch.load(np_pretrain_weights), strict = True)
        ######################################################### 
        
        
        ########################################################## seg-b0 Load
        assert seg_b0_pretrain_weights is not None, "seg_b0_pretrain_weights is required"
        weight = torch.load(seg_b0_pretrain_weights)
        if 'patch_embed1.proj.weight' in weight:
            original_weight = weight['patch_embed1.proj.weight']  # [32, 3, 7, 7]
            original_bias = weight['patch_embed1.proj.bias']      # [32]
            
            # 将3通道权重转换为1通道权重（取平均值）
            new_weight = original_weight.mean(dim=1, keepdim=True)  # [32, 1, 7, 7]
            
            # 更新权重字典
            weight['patch_embed1.proj.weight'] = new_weight
            
        self.noise_backbone.load_state_dict(weight, strict = False)
        ########################################################## 
        
        
        ########################################################## seg-b2 Load
        assert seg_b2_pretrain_weights is not None, "seg_b2_pretrain_weights is required"
        weight = torch.load(seg_b2_pretrain_weights)
        self.image_backbone.load_state_dict(weight, strict = False)
        ##########################################################  

        
        self.noise_extractor.requires_grad_(False)

        ########################################################## frequency branch (ablation only)
        # Built after every baseline module, so the baseline parts are constructed and initialised
        # exactly as in the baseline run, in all three configurations.
        if self.use_freq_branch:
            self.freq_transform = FrequencyTransform(freq_type, self.freq_block)
            # Same encoder as the noise branch (SegFormer-b0 with top-k masks), 3-channel input,
            # so the ImageNet b0 weights load as they are.
            self.freq_backbone = MixVisionTransformer_b0(in_chans = 3, sparse_ratio = 0.25)
            self.freq_backbone.load_state_dict(torch.load(seg_b0_pretrain_weights), strict = False)
            if fusion == "naa":
                # Its masks come from top-k indices, so no gradient can reach it: it is a fixed
                # feature extractor, exactly like the baseline noise branch. Freeze it explicitly.
                self.freq_backbone.requires_grad_(False)
            else:
                self.freq_fusion = FreqFusionInject()
            print(f"[NFA_ViT] frequency branch ON: freq_type={freq_type} freq_block={self.freq_block} "
                  f"fusion={fusion}")
        ##########################################################

    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
            
    def _freq_image_features(self, image, noise_features, noise_guided_masks):
        """Image-branch features with the frequency branch fused in (use_freq_branch only)."""
        # FFT/DCT in float32 regardless of AMP.
        with torch.autocast(device_type=image.device.type, enabled=False):
            freq = self.freq_transform(image)
        if self.fusion == "naa":
            with torch.no_grad():
                _, freq_masks = self.freq_backbone(freq)
            # Union: a key stays attendable if the noise OR the frequency branch selects it.
            masks = [torch.maximum(n, f) for n, f in zip(noise_guided_masks, freq_masks)]
            return self.image_backbone(image, masks)
        # concat: noise masks as in the baseline; fused features added after each image stage.
        # Noise features are detached so the noise branch stays untrained, as in the baseline.
        freq_features, _ = self.freq_backbone(freq)
        noise_features = [n.detach() for n in noise_features]
        inject = lambda s, x: self.freq_fusion(s, x, noise_features[s], freq_features[s])
        return self.image_backbone(image, noise_guided_masks, inject=inject)

    def forward(self, image, mask, label, *args, **kwargs):
        noise = self.noise_extractor(image)
        
        noise_features, noise_guided_masks = self.noise_backbone(noise)
        if self.use_freq_branch:
            image_features = self._freq_image_features(image, noise_features, noise_guided_masks)
        else:
            image_features = self.image_backbone(image, noise_guided_masks)
        
        
        pred_mask = self.seg_decoder(image_features) 
        # pred_mask = self.seg_decoder(image_features, noise_features)
        pred_mask = F.interpolate(pred_mask, size=(image.shape[2], image.shape[3]), mode='bilinear', align_corners=False)
        
        pred = self.cls_decoder(image_features[-1])
        
        seg_loss = self.seg_loss(pred_mask, mask)
        
        label = label.unsqueeze(-1).float()
        cls_loss = self.cls_loss(pred, label)
        
        loss = seg_loss + 0.5 * cls_loss
        # loss = seg_loss
        
        
        pred_mask = torch.sigmoid(pred_mask.float())
        
        # squeeze(-1), not squeeze(): a batch of 1 must stay shape [1] for the image-level evaluators
        pred_label = torch.sigmoid(pred.float()).squeeze(-1)
        
        output_dict = {
            # loss for backward
            "backward_loss": loss,
            # predicted mask, will calculate for metrics automatically
            "pred_mask": pred_mask,
            # predicted binaray label, will calculate for metrics automatically
            "pred_label": pred_label,

            # ----values below is for visualization----
            # automatically visualize with the key-value pairs
            "visual_loss": {
                "predict_loss": loss,
                'predict_mask_loss': seg_loss,
                'predict_label_loss': cls_loss,
            },

            "visual_image": {
                "pred_mask": pred_mask,
            }
            # -----------------------------------------
        }
        return output_dict
        
