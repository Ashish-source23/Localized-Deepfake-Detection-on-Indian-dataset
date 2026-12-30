"""Fetch the real images used by BR-Gen, according to RealImage/*/<name>_image_list.txt.

Usage (on the cluster, via Slurm: see download_real_images.sh):
    pip install requests remotezip tqdm

    # Reads ~/ZIF/dataset/BR-Gen/RealImage/*/ lists, writes to ~/ZIF/dataset/real_images/{COCO,Places,ImageNet}

    # COCO: only the 5000 listed files are fetched (HTTP range requests into train2017.zip)
    python download_real_images.py coco

    # Places: streams the (huge, uncompressed) tar and stops once all files are found.
    # If you already have the tar locally, pass it with --places-src to avoid the download.
    python download_real_images.py places
    python download_real_images.py places --places-src D:\\data\\train_large_places365standard.tar

    # ImageNet: needs an image-net.org account, so there is no public URL.
    # Download ILSVRC2012_img_train.tar manually and point at it (a local file is
    # seeked through, so only the needed class tars are read).
    python download_real_images.py imagenet --imagenet-src D:\\data\\ILSVRC2012_img_train.tar

    python download_real_images.py all --imagenet-src ...
"""
import argparse
import io
import os
import shutil
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import urllib3
from tqdm import tqdm

# Cluster layout: ~/ZIF/dataset/BR-Gen/{Forged,Mask,RealImage}; images go to ~/ZIF/dataset/real_images
DATASET_DIR = Path.home() / "ZIF" / "dataset"
LIST_DIR = DATASET_DIR / "BR-Gen" / "RealImage"

COCO_URL = "http://images.cocodataset.org/zips/train2017.zip"
PLACES_URL = "http://data.csail.mit.edu/places/places365/train_large_places365standard.tar"
# Smaller alternative (256x256 resized, NOT the original resolution):
# http://data.csail.mit.edu/places/places365/train_256_places365standard.tar


def read_list(name):
    path = LIST_DIR / name / f"{name}_image_list.txt"
    names = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    # tolerate "index<TAB>filename" format
    return [n.split()[-1] for n in names]


def open_tar(src, stream):
    """Return a TarFile for a local path (seekable) or URL (sequential stream)."""
    if str(src).startswith(("http://", "https://")):
        r = requests.get(src, stream=True, timeout=60)
        r.raise_for_status()
        return tarfile.open(fileobj=r.raw, mode="r|")
    return tarfile.open(src, mode="r|" if stream else "r:")


# ---------------------------------------------------------------- COCO
def download_coco(out_dir, workers):
    try:
        from remotezip import RemoteZip
    except ImportError:
        sys.exit("pip install remotezip")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in read_list("COCO") if not (out_dir / n).exists()]
    print(f"COCO: {len(todo)} to download")
    if not todo:
        return
    import threading
    local = threading.local()

    def fetch(name):
        if not hasattr(local, "z"):
            local.z = RemoteZip(COCO_URL)
        try:
            (out_dir / name).write_bytes(local.z.read(f"train2017/{name}"))
            return None
        except Exception as e:  # noqa: BLE001
            return f"{name}: {e}"

    with ThreadPoolExecutor(workers) as ex:
        errs = [e for e in tqdm(ex.map(fetch, todo), total=len(todo), mininterval=60) if e]
    for e in errs:
        print("FAILED", e)


# ---------------------------------------------------------------- Places
def places_keys(member_name):
    """'data_large/h/hangar/outdoor/00002800.jpg' -> candidates like 'h-hangar-outdoor-00002800.jpg'."""
    parts = member_name.strip("/").split("/")
    return ["-".join(parts[-k:]) for k in (3, 4)]


def _scan_places(tar, out_dir, wanted, bar, resume):
    """Extract wanted files from a tar stream. With `resume=(base_offset, state_file)`,
    records the byte offset of the next header every 500 members."""
    base, state = resume if resume else (0, None)
    for i, m in enumerate(tar):
        nxt = base + m.offset_data + -(-m.size // 512) * 512
        if state and i % 500 == 0:
            state.write_text(str(nxt))
        if not m.isfile():
            continue
        key = next((k for k in places_keys(m.name) if k in wanted), None)
        if key is None:
            continue
        (out_dir / key).write_bytes(tar.extractfile(m).read())
        wanted.discard(key)
        bar.update(1)
        if not wanted:
            break
    return nxt if wanted else 0


def download_places(out_dir, src):
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {n for n in read_list("Places") if not (out_dir / n).exists()}
    print(f"Places: {len(wanted)} to extract from {src}")
    if not wanted:
        return
    bar = tqdm(total=len(wanted), mininterval=60)  # slow refresh: output goes to a Slurm log
    is_url = str(src).startswith(("http://", "https://"))
    if not is_url:
        _scan_places(open_tar(src, stream=True), out_dir, wanted, bar, None)
    else:
        # The stream takes many hours and can drop; reconnect with a Range request at the
        # last member boundary (tar headers are 512-byte aligned) and carry on.
        state = out_dir / ".resume_offset"
        offset = int(state.read_text()) if state.exists() else 0
        while wanted:
            try:
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                r = requests.get(src, stream=True, timeout=120, headers=headers)
                r.raise_for_status()
                tar = tarfile.open(fileobj=r.raw, mode="r|")
                offset = _scan_places(tar, out_dir, wanted, bar, (offset, state))
                break
            except (requests.RequestException, urllib3.exceptions.HTTPError,
                    tarfile.ReadError, OSError) as e:
                offset = int(state.read_text()) if state.exists() else offset
                print(f"\nstream dropped ({e!r}); resuming at byte {offset}")
    bar.close()
    if wanted:
        print(f"Places: {len(wanted)} not found, e.g. {sorted(wanted)[:3]}")


# ---------------------------------------------------------------- ImageNet
def download_imagenet(out_dir, src):
    if not src:
        sys.exit("ImageNet needs --imagenet-src (path or URL of ILSVRC2012_img_train.tar; "
                 "download requires an image-net.org account).")
    out_dir.mkdir(parents=True, exist_ok=True)
    by_class = {}
    for n in read_list("ImageNet"):
        if not (out_dir / n).exists():
            by_class.setdefault(n.split("_")[0], set()).add(n)
    total = sum(len(v) for v in by_class.values())
    print(f"ImageNet: {total} images in {len(by_class)} classes to extract from {src}")
    if not total:
        return
    bar = tqdm(total=total, mininterval=60)
    if Path(src).is_dir():
        # Already-extracted layout (e.g. Kaggle): find the <wnid>/ class folders anywhere under src.
        class_dirs = {}
        for root, dirs, _ in os.walk(src):
            for d in [d for d in dirs if d in by_class]:
                class_dirs[d] = Path(root) / d
                dirs.remove(d)  # do not descend into class folders
        for wnid, names in by_class.items():
            for n in sorted(names):
                f = class_dirs.get(wnid, Path()) / n
                if wnid in class_dirs and f.is_file():
                    shutil.copyfile(f, out_dir / n)
                    bar.update(1)
                else:
                    print(f"\nmissing {n}")
        bar.close()
        return
    is_url = str(src).startswith(("http://", "https://"))
    with open_tar(src, stream=is_url) as outer:
        for m in outer:
            wnid = Path(m.name).stem
            if not m.isfile() or wnid not in by_class:
                continue
            wanted = by_class.pop(wnid)
            data = outer.extractfile(m).read()  # one class tar, ~140 MB
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as inner:
                for im in inner:
                    if im.name in wanted:
                        (out_dir / im.name).write_bytes(inner.extractfile(im).read())
                        wanted.discard(im.name)
                        bar.update(1)
            if wanted:
                print(f"\n{wnid}: missing {sorted(wanted)[:3]}")
            if not by_class:
                break
    bar.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["coco", "places", "imagenet", "all"])
    ap.add_argument("--dataset-dir", type=Path, default=DATASET_DIR,
                    help="folder containing BR-Gen/RealImage/*_image_list.txt (default: ~/ZIF/dataset)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output root (default: <dataset-dir>/real_images)")
    ap.add_argument("--workers", type=int, default=8, help="COCO parallel downloads (cluster limit: 20 CPUs/job)")
    ap.add_argument("--places-src", default=PLACES_URL, help="Places train tar: local path or URL")
    ap.add_argument("--imagenet-src", default=None, help="ILSVRC2012_img_train.tar: local path or URL")
    a = ap.parse_args()
    global LIST_DIR
    LIST_DIR = a.dataset_dir / "BR-Gen" / "RealImage"
    if not LIST_DIR.is_dir():
        sys.exit(f"list folder not found: {LIST_DIR}")
    a.out = a.out or a.dataset_dir / "real_images"

    if a.dataset in ("coco", "all"):
        download_coco(a.out / "COCO", a.workers)
    if a.dataset in ("places", "all"):
        download_places(a.out / "Places", a.places_src)
    if a.dataset in ("imagenet", "all"):
        download_imagenet(a.out / "ImageNet", a.imagenet_src)


if __name__ == "__main__":
    main()
