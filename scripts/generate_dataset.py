import cv2
import os
import glob
import albumentations as A
import numpy as np

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = "/home/harsh/Documents/gazebo_gefier_r1-main"
SOURCE_DIR = f"{BASE_DIR}/datasets/source_images" 
OUTPUT_DIR = f"{BASE_DIR}/datasets/signs"

# Order must match your signs.yaml
CLASSES = [
    'ID_1', 'ID_2', 'ID_3', 'ID_4', 
    'down', 'left', 'right', 'up', 
    'stop', 'turnAround'
]

# ── The Bright Simulation Pipeline ───────────────────────────────────────────
transform = A.Compose([
    # 1. Zoom and Distance (Preserved for far-away camera simulation)
    A.ShiftScaleRotate(
        shift_limit=0.1, 
        scale_limit=(-0.7, 0.5), 
        rotate_limit=5, 
        border_mode=cv2.BORDER_CONSTANT, 
        value=(255, 255, 255), # Padded with WHITE instead of black
        p=1.0
    ),
    
    # 2. Bright Color Filters ONLY
    # Brightness_limit is strictly positive (0.0 to 0.3) so it never darkens
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=15, p=0.8),
    A.RandomBrightnessContrast(brightness_limit=(0.0, 0.3), contrast_limit=0.3, p=0.8),
    A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.7),
    
    # 3. Perspective & Light Blur (Simulating robot movement)
    A.Perspective(scale=(0.05, 0.1), keep_size=True, pad_mode=cv2.BORDER_CONSTANT, pad_val=(255, 255, 255), p=0.7),
    A.GaussNoise(var_limit=(10.0, 30.0), p=0.5),
    A.MotionBlur(blur_limit=5, p=0.4),
    
    # Final Standard size for YOLO, padded with white
    A.PadIfNeeded(min_height=640, min_width=640, border_mode=cv2.BORDER_CONSTANT, value=(255, 255, 255)),
    A.Resize(640, 640)
])

def generate_data(variants_per_source_image=100): 
    for class_id, class_name in enumerate(CLASSES):
        # Dynamically find ALL files belonging to this class (e.g., left.png, left2.jpeg)
        search_pattern = os.path.join(SOURCE_DIR, f"{class_name}*.*")
        image_paths = glob.glob(search_pattern)
        
        # Filter for actual images just to be safe
        valid_ext = ('.png', '.jpg', '.jpeg')
        image_paths = [p for p in image_paths if p.lower().endswith(valid_ext)]

        if not image_paths:
            print(f"Warning: Could not find ANY original images for {class_name}")
            continue

        print(f"Processing '{class_name}' ({len(image_paths)} source images found)...")

        image_counter = 0
        total_variants_for_class = variants_per_source_image * len(image_paths)

        for img_path in image_paths:
            image = cv2.imread(img_path)
            if image is None:
                continue
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            for _ in range(variants_per_source_image):
                augmented = transform(image=image)['image']
                augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)

                # 80/20 Train/Val Split
                subfolder = "train" if image_counter < (total_variants_for_class * 0.8) else "val"
                img_dir = os.path.join(OUTPUT_DIR, subfolder, "images")
                lbl_dir = os.path.join(OUTPUT_DIR, subfolder, "labels")
                os.makedirs(img_dir, exist_ok=True)
                os.makedirs(lbl_dir, exist_ok=True)

                fname = f"{class_name}_{image_counter}.jpg"
                cv2.imwrite(os.path.join(img_dir, fname), augmented_bgr)

                # Create YOLO Label
                with open(os.path.join(lbl_dir, f"{class_name}_{image_counter}.txt"), 'w') as f:
                    f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")
                
                image_counter += 1

if __name__ == "__main__":
    generate_data()
    print("Bright simulation dataset generation complete.")