import os
import time
import cv2
import numpy as np
from picamera2 import Picamera2
from linuxpy.video.device import Device

RGB_CAM_ID = 0
NOIR_CAM_ID = 1
THERMAL_DEV_ID = 16

FRAME_W = 640
FRAME_H = 480

THERMAL_RAW_WIDTH = 256
THERMAL_RAW_HEIGHT = 392
EXPECTED_BYTES = THERMAL_RAW_WIDTH * THERMAL_RAW_HEIGHT * 2

SAVE_DIR = "captures"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- COMBINED VIEW LAYOUT ----------------
# RGB and NOIR sit side by side on top (each TILE_W x TILE_H).
# THERMAL sits in its own row underneath, stretched to span the
# same total width as the row above it.
TILE_W = 480
TILE_H = 360
THERMAL_ROW_W = TILE_W * 2
THERMAL_ROW_H = 360
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX


def make_tile(img, label, target_w=TILE_W, target_h=TILE_H):
    """Resize `img` to fit inside (target_w, target_h) without distorting
    its aspect ratio, center it on a black canvas of that exact size, and
    stamp a text label in the corner."""
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if resized.ndim == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    tile = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    tile[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    cv2.putText(tile, label, (10, 25), LABEL_FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return tile

# ---------------- RGB ----------------
rgb_cam = Picamera2(RGB_CAM_ID)
rgb_cam.configure(
    rgb_cam.create_preview_configuration(
        main={"size": (FRAME_W, FRAME_H)},
        buffer_count=2
    )
)
rgb_cam.start()

# ---------------- NOIR ----------------
noir_cam = Picamera2(NOIR_CAM_ID)
noir_cam.configure(
    noir_cam.create_preview_configuration(
        main={"size": (FRAME_W, FRAME_H)},
        buffer_count=2
    )
)
noir_cam.start()

# ---------------- THERMAL ----------------
thermal_dev = Device.from_id(THERMAL_DEV_ID)
thermal_dev.open()
thermal_stream = iter(thermal_dev)

print("--------------------------------------")
print("Drone Camera Viewer")
print("S   -> Save Screenshot")
print("ESC -> Exit")
print("--------------------------------------")

while True:
    rgb_frame = rgb_cam.capture_array()
    rgb_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

    noir_frame = noir_cam.capture_array()
    noir_frame = cv2.cvtColor(noir_frame, cv2.COLOR_RGB2BGR)

    try:
        frame = next(thermal_stream)
    except StopIteration:
        thermal_stream = iter(thermal_dev)
        continue

    img = np.frombuffer(bytes(frame), dtype=np.uint8)
    if len(img) != EXPECTED_BYTES:
        continue

    img = img.reshape((THERMAL_RAW_HEIGHT, THERMAL_RAW_WIDTH, 2))

    thermal_bgr = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)

    bottom_half = thermal_bgr[196:, :]

    thermal = cv2.rotate(bottom_half, cv2.ROTATE_90_COUNTERCLOCKWISE)

    thermal_gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)

    thermal_display = cv2.applyColorMap(thermal_gray, cv2.COLORMAP_INFERNO)

    rgb_tile = make_tile(rgb_frame, "RGB")
    noir_tile = make_tile(noir_frame, "NOIR")
    thermal_tile = make_tile(thermal_display, "THERMAL",
                              target_w=THERMAL_ROW_W, target_h=THERMAL_ROW_H)

    top_row = np.hstack((rgb_tile, noir_tile))
    combined = np.vstack((top_row, thermal_tile))

    cv2.imshow("Drone Camera Viewer", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        ts = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f"{SAVE_DIR}/{ts}_rgb.png", rgb_frame)
        cv2.imwrite(f"{SAVE_DIR}/{ts}_noir.png", noir_frame)
        cv2.imwrite(f"{SAVE_DIR}/{ts}_thermal_raw.png", thermal_gray)
        cv2.imwrite(f"{SAVE_DIR}/{ts}_thermal_color.png", thermal_display)
        cv2.imwrite(f"{SAVE_DIR}/{ts}_combined.png", combined)
        print(f"Saved {ts}")
    elif key == 27:
        break

rgb_cam.stop()
noir_cam.stop()
thermal_dev.close()
cv2.destroyAllWindows()