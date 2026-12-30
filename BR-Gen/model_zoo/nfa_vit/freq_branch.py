"""Frequency-domain branch for NFA-ViT (ablation; only built when use_freq_branch is on).

Nothing in here is used by the baseline. NFA_ViT constructs these modules only when
use_freq_branch=true, so with the flag off the model, its parameters, its state_dict and its
random-number consumption are exactly the baseline's.

Pieces:
  FrequencyTransform  parameter-free image -> 3-channel frequency map, same H x W as the image
                      (fft | dct | haar), computed on the fly in float32.
  FreqFusionInject    fusion=concat: per stage, 1x1 conv([noise_i ; freq_i]) -> image-stage channels,
                      zero-initialised, added to the image branch's stage output.
  MixVisionTransformer_b2_Inject
                      the unchanged image backbone, plus a hook after each stage for the concat
                      fusion. Same parameters (and state_dict keys) as MixVisionTransformer_b2.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .imagebackbone_segformer_b2 import MixVisionTransformer_b2

FREQ_TYPES = ("fft", "dct", "haar")
FUSIONS = ("naa", "concat")


def as_bool(v):
    """Accept true/false/1/0/yes/no from the command line (IMDLBenCo builds CLI flags from the
    model signature, so the flag arrives as a string)."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off", "none", ""):
        return False
    raise ValueError(f"use_freq_branch must be true/false, got {v!r}")


class FrequencyTransform(nn.Module):
    """Image (B, 3, H, W) -> frequency map (B, 3, H, W), per channel, no learnable parameters.

    fft : log(1 + |FFT|), fftshifted. With block > 0 the FFT is taken per non-overlapping
          block x block tile (fftshift inside each tile), so each tile stays at its image location;
          block = 0 takes one FFT of the whole image (positions are then frequencies, not locations).
    dct : log(1 + |DCT-II|) per block x block tile (JPEG-style); block = 0 means the whole image.
    haar: Haar wavelet residual = image minus its one-level Haar low-pass (LL) reconstruction,
          i.e. the LH + HL + HH detail. Already spatially aligned; block is ignored.

    Every output channel is then standardised per image (zero mean, unit std), so the encoder
    sees a well-scaled input whatever the transform.
    """

    def __init__(self, freq_type="fft", block=8):
        super().__init__()
        if freq_type not in FREQ_TYPES:
            raise ValueError(f"freq_type must be one of {FREQ_TYPES}, got {freq_type!r}")
        if block < 0:
            raise ValueError("freq_block must be >= 0")
        self.freq_type, self.block = freq_type, int(block)
        if freq_type == "dct" and self.block > 0:
            self.register_buffer("dct_mat", self._dct_matrix(self.block), persistent=False)

    @staticmethod
    def _dct_matrix(n):
        k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
        i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
        m = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
        m[0] /= math.sqrt(2.0)                      # orthonormal DCT-II
        return m.float()

    def _to_blocks(self, x):
        b = self.block
        B, C, H, W = x.shape
        ph, pw = (-H) % b, (-W) % b
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        Hp, Wp = x.shape[-2:]
        t = x.reshape(B, C, Hp // b, b, Wp // b, b).permute(0, 1, 2, 4, 3, 5)   # B C nh nw b b
        return t, (H, W, Hp, Wp)

    def _from_blocks(self, t, size):
        H, W, Hp, Wp = size
        B, C = t.shape[:2]
        x = t.permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hp, Wp)
        return x[..., :H, :W]

    @staticmethod
    def _standardise(f):
        mean = f.mean(dim=(-2, -1), keepdim=True)
        std = f.std(dim=(-2, -1), keepdim=True)
        return (f - mean) / (std + 1e-6)

    def forward(self, x):
        x = x.float()
        if self.freq_type == "haar":
            low = F.interpolate(F.avg_pool2d(x, 2, ceil_mode=True), scale_factor=2, mode="nearest")
            f = x - low[..., : x.shape[-2], : x.shape[-1]]
        elif self.freq_type == "fft":
            if self.block > 0:
                t, size = self._to_blocks(x)
                spec = torch.fft.fftshift(torch.fft.fft2(t, norm="ortho"), dim=(-2, -1))
                f = self._from_blocks(torch.log1p(spec.abs()), size)
            else:
                spec = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
                f = torch.log1p(spec.abs())
        else:  # dct
            if self.block > 0:
                t, size = self._to_blocks(x)
                d = self.dct_mat.to(t.dtype)
                coef = d @ t @ d.transpose(0, 1)
                f = self._from_blocks(torch.log1p(coef.abs()), size)
            else:
                H, W = x.shape[-2:]
                dh = self._dct_matrix(H).to(x.device, x.dtype)
                dw = self._dct_matrix(W).to(x.device, x.dtype)
                f = torch.log1p((dh @ x @ dw.transpose(0, 1)).abs())
        return self._standardise(f)


class FreqFusionInject(nn.Module):
    """fusion=concat: stage i gets  x_i += Conv1x1([noise_i ; freq_i]).

    The 1x1 convs start at zero (weights and bias), so at initialisation the model computes exactly
    the baseline function; the fused signal is learned from there.
    """

    def __init__(self, noise_dims=(32, 64, 160, 256), freq_dims=(32, 64, 160, 256),
                 image_dims=(64, 128, 320, 512)):
        super().__init__()
        self.proj = nn.ModuleList(
            nn.Conv2d(n + f, c, kernel_size=1) for n, f, c in zip(noise_dims, freq_dims, image_dims))
        for p in self.proj:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self, stage, x, noise_feat, freq_feat):
        return x + self.proj[stage](torch.cat([noise_feat, freq_feat], dim=1))


class MixVisionTransformer_b2_Inject(MixVisionTransformer_b2):
    """MixVisionTransformer_b2 with an optional hook after each stage's output.

    Adds no parameters: the state_dict keys equal the base class's, so the same pretrained b2
    weights load. With inject=None the forward is exactly the base forward (checked by
    tools/check_freq_branch.py).
    """

    def forward(self, x, noise_guided_masks=None, inject=None):
        B = x.shape[0]
        outs = []
        for s in range(4):
            x, H, W = getattr(self, f"patch_embed{s + 1}").forward(x)
            for blk in getattr(self, f"block{s + 1}"):
                x = blk.forward(x, H, W, noise_guided_masks[s])
            x = getattr(self, f"norm{s + 1}")(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            if inject is not None:
                x = inject(s, x)
            outs.append(x)
        return outs
