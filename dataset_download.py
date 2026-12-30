from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="clpbc/BR-Gen",
    repo_type="dataset",
    local_dir="D:\ZIF",
    max_workers=8,
)
print("Downloaded to:", path)
