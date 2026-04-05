import os
import torch
from ultralytics import YOLO

# ══════════════════════════════════════════════════════════════════════════════
#  PYTORCH 2.6+ SECURITY FIX
# ══════════════════════════════════════════════════════════════════════════════
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = "/home/harsh/Documents/gazebo_gefier_r1-main"
DATASET_PATH = os.path.join(BASE_DIR, "datasets/signs")
YAML_PATH = os.path.join(DATASET_PATH, "signs.yaml")

def main():
    print("🚀 Initializing YOLOv8n model for Simulation Training...")
    model = YOLO('yolov8n.pt')

    print(f"Starting training on {DATASET_PATH}...")
    
    # ── Simulation-Tuned Parameters ──────────────────────────────────────────
    model.train(
        data=YAML_PATH,
        epochs=50,          # 50 is the sweet spot for a quick, accurate sim model
        imgsz=640,
        device=0,           # Forces use of the RTX 4050
        batch=32,           # 32 prevents the OOM crash while staying fast
        patience=15,        # Stops early if it memorizes the sim dataset quickly
        project=os.path.join(BASE_DIR, "runs"),
        name="r1_sign_detection",
        exist_ok=True
    )

    print("\n✅ Simulation Training Complete!")
    print(f"Best weights saved to: {BASE_DIR}/runs/r1_sign_detection/weights/best.pt")

if __name__ == '__main__':
    main()