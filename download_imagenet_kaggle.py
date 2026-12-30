"""Download the Kaggle ILSVRC2012 dataset (thbdh5765/ilsvrc2012) into ~/ZIF/kaggle_cache and print its layout.

Needs Kaggle credentials: ~/.kaggle/kaggle.json (chmod 600) or KAGGLE_USERNAME / KAGGLE_KEY.
The whole dataset is downloaded (~100+ GB); delete ~/ZIF/kaggle_cache once the 5000 images are extracted.
"""
import os
from pathlib import Path

# Must be set before kagglehub is imported: keeps the cache out of ~/.cache (home quota) and easy to delete.
os.environ.setdefault("KAGGLEHUB_CACHE", str(Path.home() / "ZIF" / "kaggle_cache"))

import kagglehub  # noqa: E402

path = Path(kagglehub.dataset_download("thbdh5765/ilsvrc2012"))
print("Path to dataset files:", path, flush=True)

# Show the layout (2 levels) so download_real_images.py can be pointed at the right place.
for p in sorted(path.iterdir())[:20]:
    print(" ", p.name, "(dir)" if p.is_dir() else f"({p.stat().st_size / 1e9:.1f} GB)")
    if p.is_dir():
        for q in sorted(p.iterdir())[:5]:
            print("     ", q.name)
