import os
import urllib.request

files = [
    ("https://huggingface.co/camenduru/GVHMR/resolve/main/dpvo/dpvo.pth", "inputs/checkpoints/dpvo/dpvo.pth"),
    ("https://huggingface.co/camenduru/GVHMR/resolve/main/gvhmr/gvhmr_siga24_release.ckpt", "inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt"),
    ("https://huggingface.co/camenduru/GVHMR/resolve/main/hmr2/epoch%3D10-step%3D25000.ckpt", "inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt"),
    ("https://huggingface.co/camenduru/GVHMR/resolve/main/vitpose/vitpose-h-multi-coco.pth", "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth"),
    ("https://huggingface.co/camenduru/GVHMR/resolve/main/yolo/yolov8x.pt", "inputs/checkpoints/yolo/yolov8x.pt"),
]

for url, path in files:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading {path}...")
    urllib.request.urlretrieve(url, path)