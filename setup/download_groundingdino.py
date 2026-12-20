from huggingface_hub import hf_hub_download
import os

os.makedirs("./deps", exist_ok=True)

repo_id = "ShilongLiu/GroundingDINO"
filename = "groundingdino_swinb_cogcoor.pth"

print(f"Downloading {filename} (938MB)...")
print("This may take a while...")

local_file = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    local_dir="./deps/GroundingDINO",
    local_dir_use_symlinks=False
)

print(f"✓ Downloaded to: {local_file}")
