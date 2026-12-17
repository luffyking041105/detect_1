# Downloads the VisDrone YOLO11 weights from Hugging Face (dronefreak/*, AGPL-3.0).
import os
import urllib.request

FILES = {
    "weights/visdrone_yolo11m.pt": "https://huggingface.co/dronefreak/visdrone-yolo11m/resolve/main/best.pt",
    "weights/visdrone_yolo11s.pt": "https://huggingface.co/dronefreak/visdrone-yolo11s/resolve/main/best.pt",
}

os.makedirs("weights", exist_ok=True)
for path, url in FILES.items():
    if os.path.exists(path):
        print("already have", path)
        continue
    print("downloading", url)
    urllib.request.urlretrieve(url, path)
    print("  ->", path, f"{os.path.getsize(path) / 1e6:.1f} MB")
