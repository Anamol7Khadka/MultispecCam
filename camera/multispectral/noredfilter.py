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
# 2x2 grid: RGB | NOIR on top, RED | THERMAL on bottom.
# All four tiles share the same size so the grid lines up cleanly.
# (Total canvas is still 960x720, same footprint as the old 2-row layout.)
TILE_W = 480
TILE_H = 360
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


def extract_red_channel(bgr_frame):
    """Pull the red band out of a BGR frame.

    OpenCV stores color images as Blue-Green-Red, so the red channel is
    index 2 (the third value returned by cv2.split). The result is a
    single-channel array -- raw red intensity per pixel, no color info
    attached. This is the form you want if you're going to use it in a
    numeric calculation later (NDVI-style math, thresholding, etc.)
    rather than just looking at it.
    """
    b, g, r = cv2.split(bgr_frame)
    return r


def red_channel_to_display(red_channel):
    """Turn raw red-channel intensity into something viewable as red.

    Zero out the blue and green channels and put the red intensity back
    in the red slot. This is purely cosmetic -- it doesn't change the
    underlying data, just makes it read visually as "the red band" in
    the live viewer.
    """
    zeros = np.zeros_like(red_channel)
    return cv2.merge([zeros, zeros, red_channel])  # B, G, R order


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

    # Red band pulled from the (now filter-less) RGB sensor.
    red_channel = extract_red_channel(rgb_frame)
    red_display = red_channel_to_display(red_channel)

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
    red_tile = make_tile(red_display, "RED")
    thermal_tile = make_tile(thermal_display, "THERMAL")

    top_row = np.hstack((rgb_tile, noir_tile))
    bottom_row = np.hstack((red_tile, thermal_tile))
    combined = np.vstack((top_row, bottom_row))

    cv2.imshow("Drone Camera Viewer", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        ts = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(f"{SAVE_DIR}/{ts}_rgb.png", rgb_frame)
        cv2.imwrite(f"{SAVE_DIR}/{ts}_noir.png", noir_frame)
        cv2.imwrite(f"{SAVE_DIR}/{ts}_red.png", red_channel)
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