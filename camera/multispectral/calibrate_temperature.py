from linuxpy.video.device import Device

import cv2
import numpy as np
import json

from config import *
from utils import *

# ==========================================
# STATE
# ==========================================

points       = []
temps        = []
click_coords = []
current_gray = None

# ==========================================
# MOUSE CALLBACK
# ==========================================

def on_click(event, x, y, flags, param):

    global current_gray

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if current_gray is None:
        return

    value = int(current_gray[y, x])

    try:
        temp = float(
            input(
                f"  >> Temperature at ({x},{y}) "
                f"[pixel={value}] in °C: "
            )
        )
    except ValueError:
        print("  Invalid input — skipped")
        return

    points.append(value)
    temps.append(temp)
    click_coords.append((x, y))

    print(
        f"  Saved: pixel={value}  temp={temp:.1f} °C"
        f"  (total={len(points)})"
    )

# ==========================================
# THERMAL DEVICE
# ==========================================

dev = Device.from_id(THERMAL_DEV_ID)
dev.open()

cv2.namedWindow("THERMAL")
cv2.setMouseCallback("THERMAL", on_click)

print()
print("===================================")
print("CLICK THERMAL REFERENCES")
print("PRESS S TO SAVE  |  ESC TO EXIT")
print("===================================")
print()

# ==========================================
# LOOP
# ==========================================

for frame in dev:

    data = bytes(frame)
    img  = np.frombuffer(data, dtype=np.uint8)

    img = img.reshape(
        (THERMAL_RAW_HEIGHT, THERMAL_RAW_WIDTH, 2)
    )

    bgr = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)

    _, thermal = extract_thermal_frames(bgr)

    gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
    current_gray = gray

    display = cv2.applyColorMap(gray, THERMAL_COLORMAP)

    for i, (cx, cy) in enumerate(click_coords):

        cv2.circle(display, (cx, cy), 5, (255, 255, 255), -1)

        cv2.putText(
            display, f"{temps[i]:.1f}C",
            (cx + 8, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 0, 0), 3
        )

        cv2.putText(
            display, f"{temps[i]:.1f}C",
            (cx + 8, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 1
        )

    status = (
        f"Refs: {len(points)}  "
        f"{'[S] Save' if len(points) >= 2 else 'Need >= 2'}"
    )

    cv2.putText(
        display, status,
        (8, display.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (0, 0, 0), 3
    )

    cv2.putText(
        display, status,
        (8, display.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (200, 200, 200), 1
    )

    cv2.imshow("THERMAL", display)

    key = cv2.waitKey(1)

    if key == 27:
        break

    if key == ord("s"):

        if len(points) < 2:
            print("  Need at least 2 reference points")
            continue

        coeffs = np.polyfit(points, temps, 1)

        payload = {
            "coefficients": coeffs.tolist(),
            "n_references": len(points),
            "pixel_values": points,
            "temperatures": temps
        }

        with open(THERMAL_TRANSFER_PATH, "w") as f:
            json.dump(payload, f, indent=2)

        print()
        print("TEMPERATURE CALIBRATION SAVED")
        print(f"  slope={coeffs[0]:.6f}  intercept={coeffs[1]:.4f}")
        print(f"  references used: {len(points)}")

        break

# ==========================================
# CLEANUP
# ==========================================

dev.close()
cv2.destroyAllWindows()

