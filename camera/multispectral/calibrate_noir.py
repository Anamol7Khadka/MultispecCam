from picamera2 import Picamera2
import cv2
import numpy as np
import time

from config import *
from utils import *


PROCESS_W = 640
PROCESS_H = 480

rgb_cam = Picamera2(RGB_CAM_ID)
rgb_cam.configure(
    rgb_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE}
    )
)
rgb_cam.start()

noir_cam = Picamera2(NOIR_CAM_ID)
noir_cam.configure(
    noir_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE}
    )
)
noir_cam.start()


print(f"Settling AWB ({AWB_SETTLE_FRAMES} frames)...")
for _ in range(AWB_SETTLE_FRAMES):
    rgb_cam.capture_array()

meta      = rgb_cam.capture_metadata()
awb_gains = meta.get("ColourGains", (1.5, 1.5))
rgb_cam.set_controls({
    "AwbEnable":   False,
    "ColourGains": awb_gains,
})
noir_cam.set_controls({
    "AwbEnable":   False,
    "ColourGains": (1.0, 1.0),
})
print(f"AWB locked — RGB ColourGains=({awb_gains[0]:.3f}, {awb_gains[1]:.3f})")
print(f"           — NoIR ColourGains=(1.000, 1.000) [neutral, NIR only]")

time.sleep(2)

print()
print("===================================")
print("HOMOGRAPHY CALIBRATION")
print("PRESS SPACE TO CALIBRATE")
print("PRESS ESC TO EXIT")
print("===================================")
print()
print("TIP: point at a scene with strong")
print("edges — leaves, a grid, or a ruler.")
print()

while True:
    rgb  = rgb_cam.capture_array()
    noir = noir_cam.capture_array()

    rgb  = cv2.cvtColor(rgb,  cv2.COLOR_RGB2BGR)
    noir = cv2.cvtColor(noir, cv2.COLOR_RGB2BGR)

    # Resize BEFORE computing H so the saved
    # matrix is valid at processing resolution
    rgb_small  = cv2.resize(rgb,  (PROCESS_W, PROCESS_H))
    noir_small = cv2.resize(noir, (PROCESS_W, PROCESS_H))

    cv2.imshow("RGB",  rgb_small)
    cv2.imshow("NOIR", noir_small)

    key = cv2.waitKey(1)

    if key == 27:
        break

    if key == 32:
        print("Computing homography at processing resolution...")

        H = compute_homography(rgb_small, noir_small)

        det         = np.linalg.det(H)
        is_identity = np.allclose(H, np.eye(3), atol=1e-3)

        if is_identity:
            print()
            print("WARNING: calibration failed — not enough matches.")
            print("Try better lighting or a more textured scene.")
            print()
            continue

        aligned = cv2.warpPerspective(
            noir_small, H, (PROCESS_W, PROCESS_H)
        )

        non_black    = np.count_nonzero(
            cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        )
        total_px     = PROCESS_W * PROCESS_H
        coverage_pct = 100.0 * non_black / total_px

        if coverage_pct < 50.0:
            print()
            print(
                f"WARNING: warp coverage only {coverage_pct:.1f}% "
                f"— most of the NoIR frame is off-screen."
            )
            print(
                "The cameras may be too far apart or "
                "the scene has too little overlap."
            )
            print("Try repositioning and recalibrating.")
            print()
            continue

        overlay = cv2.addWeighted(
            rgb_small, 0.5,
            aligned,   0.5,
            0
        )
        lap_score = cv2.Laplacian(
            cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY),
            cv2.CV_64F
        ).var()

        print()
        print(f"  det      = {det:.4f}  (good if 0.5–2.0)")
        print(f"  coverage = {coverage_pct:.1f}%  (good if > 80%)")
        print(f"  sharpness= {lap_score:.1f}")
        print()

        np.save(HOMOGRAPHY_NOIR_PATH, H)
        print("Homography saved.")
        print(f"  → {HOMOGRAPHY_NOIR_PATH}")
        print()

        info = (
            f"det={det:.3f}  "
            f"cov={coverage_pct:.0f}%  "
            f"sharp={lap_score:.1f}"
        )
        cv2.putText(
            overlay, info,
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 0, 0), 3
        )
        cv2.putText(
            overlay, info,
            (12, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 128), 1
        )
        cv2.putText(
            overlay,
            "SAVED — check alignment, ESC to exit",
            (12, overlay.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50, (0, 0, 0), 3
        )
        cv2.putText(
            overlay,
            "SAVED — check alignment, ESC to exit",
            (12, overlay.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50, (200, 200, 200), 1
        )
        cv2.imshow("OVERLAY — RGB + aligned NoIR", overlay)
        cv2.waitKey(0)
        break

rgb_cam.stop()
noir_cam.stop()
cv2.destroyAllWindows()

