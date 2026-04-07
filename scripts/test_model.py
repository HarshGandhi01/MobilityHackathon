import os
# PyTorch 2.6+ Security Fix
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'

import cv2
import torch
from ultralytics import YOLO

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = "/home/harsh/Documents/gazebo_gefier_r1-main"
MODEL_PATH = f"{BASE_DIR}/runs/r1_sign_detection/weights/best.pt"

# Change this to test different files (e.g., 'ID_1.png' or 'left.png')
TEST_IMG_PATH = f"{BASE_DIR}/datasets/source_images/ID_4.png" 
OUTPUT_PATH = f"{BASE_DIR}/scripts/pipeline_result.jpg"

CLASSES = ['ID_1', 'ID_2', 'ID_3', 'ID_4', 'down', 'left', 'right', 'up', 'stop', 'turnAround']

def main():
    print(f"🔍 Analyzing Image: {os.path.basename(TEST_IMG_PATH)}")
    frame = cv2.imread(TEST_IMG_PATH)

    if frame is None:
        print("❌ Error: Could not read image. Check the file path.")
        return

    marker_found = False
    yolo_found = False

    # ══════════════════════════════════════════════════════════════════════════
    #  SYSTEM 1: ArUco Scanner (OpenCV 4.7+)
    # ══════════════════════════════════════════════════════════════════════════
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    
    corners, ids, _ = detector.detectMarkers(frame)

    if ids is not None:
        marker_found = True
        print(f"✅ ArUco Detected: ID {ids[0][0]}")
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        
        # Giant Blue Label for ArUco
        cv2.putText(frame, f"ARUCO ID: {ids[0][0]}", (20, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)


    # ══════════════════════════════════════════════════════════════════════════
    #  SYSTEM 2: YOLOv8 Sign Detection
    # ══════════════════════════════════════════════════════════════════════════
    # We load the model quietly to keep the terminal output clean
    model = YOLO(MODEL_PATH)
    results = model(TEST_IMG_PATH, verbose=False) 
    detections = results[0]

    if detections is not None and len(detections) > 0:
        for det in detections:
            x1, y1, x2, y2, conf, cls_id = det.tolist()
            
            if conf > 0.6: # Low threshold to catch early-training guesses
                yolo_found = True
                direction_name = CLASSES[int(cls_id)]
                print(f"✅ YOLO Detected: '{direction_name}' (Confidence: {conf*100:.1f}%)")
                
                # Draw Green Bounding Box
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                
                # Draw small standard label above box
                box_label = f"{direction_name} {conf:.2f}"
                cv2.putText(frame, box_label, (int(x1), int(y1) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Add Giant Red YOLO Label (Only if ArUco didn't already claim the top spot)
                if not marker_found:
                    cv2.putText(frame, f"YOLO: {direction_name.upper()}", (20, 60), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

    # ══════════════════════════════════════════════════════════════════════════
    #  Final Output
    # ══════════════════════════════════════════════════════════════════════════
    if not marker_found and not yolo_found:
        print("⚠️ Nothing detected in this image by either system.")

    cv2.imwrite(OUTPUT_PATH, frame)
    print(f"\n💾 Saved combined inference to: {OUTPUT_PATH}")

if __name__ == '__main__':
    main()