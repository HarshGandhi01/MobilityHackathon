import cv2
import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = "/home/harsh/Documents/gazebo_gefier_r1-main"
# We'll use your 'left' sign since we know it contains an ArUco marker
TEST_IMG_PATH = f"{BASE_DIR}/datasets/source_images/ID_3.png"
OUTPUT_PATH = f"{BASE_DIR}/scripts/test_arco_result.jpg"

def main():
    print(f"Loading test image from: {TEST_IMG_PATH}")
    frame = cv2.imread(TEST_IMG_PATH)

    if frame is None:
        print("❌ Error: Could not load image. Check the file path.")
        return

    # ── Phase 1: Setup ArUco Detector (OpenCV 4.7+ Style) ────────────────────
    # Your signs are using the 4x4 dictionary
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    aruco_params = cv2.aruco.DetectorParameters()
    
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    # ── Phase 2: Detect ──────────────────────────────────────────────────────
    print("Scanning for markers...")
    corners, ids, rejected = detector.detectMarkers(frame)

    # ── Phase 3: Process Results ─────────────────────────────────────────────
    if ids is not None:
        print(f"✅ Success! Found {len(ids)} ArUco marker(s).")
        for i, marker_id in enumerate(ids.flatten()):
            print(f"   -> Marker ID: {marker_id}")
            # Optional: Print the pixel coordinates of the 4 corners
            # print(f"   -> Corners: {corners[i][0]}")
        
        # Draw the green outline and ID on the image
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        
        # Save to disk
        cv2.imwrite(OUTPUT_PATH, frame)
        print(f"\nSaved annotated image to: {OUTPUT_PATH}")
        print("Open this file in your file explorer to verify the bounding box.")
    else:
        print("❌ No ArUco markers found in this image.")

if __name__ == '__main__':
    main()