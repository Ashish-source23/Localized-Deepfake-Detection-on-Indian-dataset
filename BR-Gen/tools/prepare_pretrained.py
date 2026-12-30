"""Fetch and convert the NFA-ViT initial weights from their public upstream sources.

Produces in model_zoo/nfa_vit/:
    noiseprint.pth                     <- DnCNN (Noiseprint++) taken from TruFor's released checkpoint
    segformer_b0_backbone_weights.pth  <- bubbliiiing/segformer-pytorch release (MiT-b0 backbone)
    segformer_b2_backbone_weights.pth  <- bubbliiiing/segformer-pytorch release (MiT-b2 backbone)

Then loads each file into the corresponding NFA-ViT submodule and reports key coverage,
because NFA_ViT loads the SegFormer weights with strict=False (mismatches would be silent).

If the cluster has no internet, run this on a login node (or locally) and copy the files over.
"""
import os
import sys
import zipfile
import argparse
import urllib.request

import torch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NFA_DIR = os.path.join(REPO_DIR, "model_zoo", "nfa_vit")
sys.path.insert(0, NFA_DIR)
from DnCNN import DnCNN  # noqa: E402
from noisebackbone_segformer_b0 import MixVisionTransformer_b0  # noqa: E402
from imagebackbone_segformer_b2 import MixVisionTransformer_b2  # noqa: E402

SEGFORMER_URL = "https://github.com/bubbliiiing/segformer-pytorch/releases/download/v1.0/{}"
TRUFOR_URL = "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip"


def get_args():
    parser = argparse.ArgumentParser("Prepare NFA-ViT pretrained weights")
    parser.add_argument("--out_dir", default=NFA_DIR)
    parser.add_argument("--cache_dir", default=os.path.join(REPO_DIR, "pretrained_cache"))
    parser.add_argument("--trufor_ckpt", default=None,
                        help="path to an already downloaded trufor.pth.tar (skips the 260MB zip download)")
    return parser.parse_args()


def download(url, path):
    if os.path.isfile(path):
        print(f"exists: {path}")
        return path
    print(f"downloading {url}")
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    return path


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without weights_only
        return torch.load(path, map_location="cpu")


def build_noiseprint(args):
    out = os.path.join(args.out_dir, "noiseprint.pth")
    ckpt_path = args.trufor_ckpt
    if ckpt_path is None:
        zip_path = download(TRUFOR_URL, os.path.join(args.cache_dir, "TruFor_weights.zip"))
        with zipfile.ZipFile(zip_path) as zf:
            member = next(n for n in zf.namelist() if n.endswith("trufor.pth.tar"))
            zf.extract(member, args.cache_dir)
        ckpt_path = os.path.join(args.cache_dir, member)

    ckpt = torch_load(ckpt_path)
    state = ckpt.get("state_dict", ckpt.get("network", ckpt)) if isinstance(ckpt, dict) else ckpt
    dncnn = {}
    for k, v in state.items():
        idx = k.find("dncnn.")
        if idx >= 0:
            dncnn[k[idx + len("dncnn."):]] = v
    if not dncnn:
        raise SystemExit(f"No 'dncnn.*' keys found in {ckpt_path}")
    torch.save(dncnn, out)
    print(f"saved {len(dncnn)} DnCNN tensors -> {out}")
    return out


def check_noiseprint(path):
    # Same config as NFA_ViT.noise_extractor; NFA_ViT loads this with strict=True.
    net = DnCNN(nplanes_in=3, nplanes_out=1, features=64, kernel=3, depth=17,
                activation="relu", lastact="linear", residual=True, bn=True)
    net.layers.load_state_dict(torch_load(path), strict=True)
    print(f"[OK] noiseprint.pth loads strictly into DnCNN.layers")


def check_backbone(name, model, path, to_one_channel=False):
    weight = torch_load(path)
    if to_one_channel and "patch_embed1.proj.weight" in weight:
        weight["patch_embed1.proj.weight"] = weight["patch_embed1.proj.weight"].mean(dim=1, keepdim=True)
    model_keys = model.state_dict()
    loadable = [k for k, v in weight.items() if k in model_keys and model_keys[k].shape == v.shape]
    missing = [k for k in model_keys if k not in weight]
    mismatched = [k for k, v in weight.items() if k in model_keys and model_keys[k].shape != v.shape]
    print(f"[{name}] {len(loadable)}/{len(model_keys)} model tensors covered, "
          f"{len(mismatched)} shape mismatches, {len(missing)} left at init")
    if missing:
        print(f"    not in checkpoint (new NFA-ViT params, expected): {missing[:8]}{' ...' if len(missing) > 8 else ''}")
    if mismatched:
        raise SystemExit(f"    shape mismatches: {mismatched[:8]}")
    if len(loadable) < 0.8 * len(weight):
        raise SystemExit(f"    too few keys matched, wrong checkpoint for {name}?")


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    for fname in ["segformer_b0_backbone_weights.pth", "segformer_b2_backbone_weights.pth"]:
        download(SEGFORMER_URL.format(fname), os.path.join(args.out_dir, fname))

    np_path = os.path.join(args.out_dir, "noiseprint.pth")
    if not os.path.isfile(np_path):
        build_noiseprint(args)
    check_noiseprint(np_path)

    check_backbone("seg-b0 (noise branch)", MixVisionTransformer_b0(in_chans=1, sparse_ratio=0.25),
                   os.path.join(args.out_dir, "segformer_b0_backbone_weights.pth"), to_one_channel=True)
    check_backbone("seg-b2 (image branch)", MixVisionTransformer_b2(in_chans=3, sparse_rate=2),
                   os.path.join(args.out_dir, "segformer_b2_backbone_weights.pth"))
    print("All pretrained weights ready in", args.out_dir)


if __name__ == "__main__":
    main()
