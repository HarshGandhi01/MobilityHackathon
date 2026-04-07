import cv2
import os

# ── Paths ────────────────────────────────────────────────────────────────────
# Writing directly to your established source folder
BASE_DIR = "/home/harsh/Documents/gazebo_gefier_r1-main"
OUTPUT_DIR = f"{BASE_DIR}/datasets/source_images"

def main():
    # Ensure the target directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Use the 4x4 dictionary (matches your test_aruco.py script)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    
    # 200x200 pixels is plenty of resolution for Gazebo textures
    marker_size = 200

    print(f"Generating ArUco markers in {OUTPUT_DIR}...")

    # Generate IDs 1 through 4 to match the classes in signs.yaml
    for marker_id in range(1, 5):
        # 1. Generate the raw black-and-white data grid
        marker_image = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)
        
        # 2. Add the mandatory white border ("quiet zone") for corner detection
        # We'll add 20 pixels of white space to all four sides
        marker_with_border = cv2.copyMakeBorder(
            marker_image, 
            top=20, bottom=20, left=20, right=20, 
            borderType=cv2.BORDER_CONSTANT, 
            value=[255, 255, 255]
        )

        # 3. Save the image to overwrite the old invalid ones (like your old ID_3.png)
        filename = f"ID_{marker_id}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        
        cv2.imwrite(filepath, marker_with_border)
        print(f"✅ Generated: {filename} (ID: {marker_id})")

if __name__ == "__main__":
    main()