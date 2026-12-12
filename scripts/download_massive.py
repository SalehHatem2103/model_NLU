from huggingface_hub import list_repo_files, snapshot_download

REPO = "AmazonScience/massive"
REV = "refs/convert/parquet"

files = [f for f in list_repo_files(REPO, repo_type="dataset", revision=REV) if f.startswith("ar-SA")]
print("الملفات اللي هتتحمل:", files)

snapshot_download(REPO, repo_type="dataset", revision=REV,
                  local_dir="raw/massive_ar", allow_patterns=["ar-SA/*"])
print("تم")