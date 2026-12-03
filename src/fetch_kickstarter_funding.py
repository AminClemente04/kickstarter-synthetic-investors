"""Download the Hugging Face dataset multabench/core-text-cls-kickstarter-funding
into data/raw/ using huggingface_hub, files unchanged (plain snapshot download).

Prints the path of each downloaded file only.
"""

from huggingface_hub import snapshot_download

REPO_ID = "multabench/core-text-cls-kickstarter-funding"
DEST = "data/raw/core-text-cls-kickstarter-funding"

paths = snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=DEST,
)
print(paths)
