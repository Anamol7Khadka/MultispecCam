from picamera2 import Picamera2
import cv2
import numpy as np
import json
import time
from config import *
from utils import *

N_AVERAGE = 8

PATCH_MARGIN = 0.25
SAT_CEILING = 230


rgb_cam = Picamera2(RGB_CAM_ID)
rgb_cam.configure(
    rgb_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE},
        buffer_count=4
    )
)
rgb_cam.start()

noir_cam = Picamera2(NOIR_CAM_ID)
noir_cam.configure(
    noir_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE},
        buffer_count=4
    )
)
noir_cam.start()

# Step 1 & 2: settle and lock AWB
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

print(f"AWB locked — RGB  ColourGains=({awb_gains[0]:.3f}, {awb_gains[1]:.3f})")
print(f"           — NoIR ColourGains=(1.000, 1.000) [neutral, NIR only]")

# Step 3: let AE settle with AWB now fixed
time.sleep(2)

# Step 4: read and freeze ExposureTime + AnalogueGain
for _ in range(10):
    rgb_cam.capture_array()
    noir_cam.capture_array()

meta_rgb      = rgb_cam.capture_metadata()
exposure_rgb  = int(meta_rgb.get("ExposureTime",  20000))
gain_rgb      = float(meta_rgb.get("AnalogueGain", 1.0))

meta_noir     = noir_cam.capture_metadata()
exposure_noir = int(meta_noir.get("ExposureTime",  20000))
gain_noir     = float(meta_noir.get("AnalogueGain", 1.0))

rgb_cam.set_controls({
    "AeEnable":     False,
    "ExposureTime": exposure_rgb,
    "AnalogueGain": gain_rgb,
})
noir_cam.set_controls({
    "AeEnable":     False,
    "ExposureTime": exposure_noir,
    "AnalogueGain": gain_noir,
})

print(f"AE  locked — RGB  ExposureTime={exposure_rgb} us  Gain={gain_rgb:.3f}")
print(f"           — NoIR ExposureTime={exposure_noir} us  Gain={gain_noir:.3f}")
time.sleep(1)

# ==========================================
# STATE
# ==========================================

# Only VALID (non-saturated) captures land here.
captures_red = []
captures_nir = []

H = np.load(HOMOGRAPHY_NOIR_PATH)

print()
print("=======================================")
print("INTENSITY CALIBRATION")
print("Fill frame with a FLAT, UNIFORM surface")
print("SPACE = capture  |  S = save  |  ESC = exit")
print("Saturated captures are DISCARDED automatically.")
print("=======================================")
print()


def sample_patch(frame_bgr):
    """Return mean pixel value of the centre patch, avoiding vignetting edges."""
    h, w = frame_bgr.shape[:2]
    y0 = int(h * PATCH_MARGIN)
    y1 = int(h * (1 - PATCH_MARGIN))
    x0 = int(w * PATCH_MARGIN)
    x1 = int(w * (1 - PATCH_MARGIN))
    patch = frame_bgr[y0:y1, x0:x1]
    return float(np.mean(patch))


def draw_patch_rect(img):
    """Draw the sampling region so the user can see exactly what's measured."""
    h, w = img.shape[:2]
    y0 = int(h * PATCH_MARGIN)
    y1 = int(h * (1 - PATCH_MARGIN))
    x0 = int(w * PATCH_MARGIN)
    x1 = int(w * (1 - PATCH_MARGIN))
    out = img.copy()
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2)
    cv2.putText(
        out, "Sampling zone",
        (x0 + 6, y0 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (0, 0, 0), 3
    )
    cv2.putText(
        out, "Sampling zone",
        (x0 + 6, y0 + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (0, 255, 255), 1
    )
    return out

while True:

    rgb  = rgb_cam.capture_array()
    noir = noir_cam.capture_array()

    rgb  = cv2.cvtColor(rgb,  cv2.COLOR_RGB2BGR)
    noir = cv2.cvtColor(noir, cv2.COLOR_RGB2BGR)

    rgb_small  = cv2.resize(rgb,  (640, 480))
    noir_small = cv2.resize(noir, (640, 480))

    aligned_noir = cv2.warpPerspective(noir_small, H, (640, 480))

    rgb_preview  = draw_patch_rect(rgb_small)
    noir_preview = draw_patch_rect(aligned_noir)

    status = (
        f"Valid captures: {len(captures_red)}"
        f"  [SPACE=capture  S=save  ESC=quit]"
    )
    cv2.putText(
        rgb_preview, status,
        (8, rgb_preview.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50, (0, 0, 0), 3
    )
    cv2.putText(
        rgb_preview, status,
        (8, rgb_preview.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50, (200, 200, 200), 1
    )

    if captures_red:
        last_red = captures_red[-1]
        last_nir = captures_nir[-1]
        reading  = f"Last valid: RED={last_red:.1f}  NIR={last_nir:.1f}"
        cv2.putText(
            noir_preview, reading,
            (8, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 0, 0), 3
        )
        cv2.putText(
            noir_preview, reading,
            (8, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 200), 1
        )

    preview = np.hstack([rgb_preview, noir_preview])
    cv2.imshow("INTENSITY CAL  [RGB | NoIR aligned]", preview)

    key = cv2.waitKey(1)

    if key == 27:
        print("Aborted — no file written.")
        break

    # ----------------------------------------
    # SPACE: capture N averaged frames
    # ----------------------------------------
    if key == 32:
        print(f"  Capturing {N_AVERAGE} frames and averaging...")

        red_readings = []
        nir_readings = []

        for i in range(N_AVERAGE):
            r = rgb_cam.capture_array()
            n = noir_cam.capture_array()
            r = cv2.cvtColor(r, cv2.COLOR_RGB2BGR)
            n = cv2.cvtColor(n, cv2.COLOR_RGB2BGR)
            r_small   = cv2.resize(r, (640, 480))
            n_small   = cv2.resize(n, (640, 480))
            n_aligned = cv2.warpPerspective(n_small, H, (640, 480))

            # Red channel only (RGB camera has red-pass filter)
            red_val = float(
                np.mean(
                    r_small[
                        int(480 * PATCH_MARGIN):int(480 * (1 - PATCH_MARGIN)),
                        int(640 * PATCH_MARGIN):int(640 * (1 - PATCH_MARGIN)),
                        2   # red channel
                    ]
                )
            )

            # NIR — equal-weight mean across channels (matches compute_ndvi)
            nir_val = float(
                np.mean(
                    n_aligned[
                        int(480 * PATCH_MARGIN):int(480 * (1 - PATCH_MARGIN)),
                        int(640 * PATCH_MARGIN):int(640 * (1 - PATCH_MARGIN)),
                        :   # all channels, equal weight
                    ]
                )
            )

            red_readings.append(red_val)
            nir_readings.append(nir_val)

        mean_red = float(np.mean(red_readings))
        mean_nir = float(np.mean(nir_readings))

        print(f"  Measured: RED={mean_red:.1f}  NIR={mean_nir:.1f}")

        # ── SATURATION CHECK ──────────────────────────────────────
        # Physically: above ~230 the sensor is in the nonlinear knee.
        # RED saturates before NIR (stronger filter absorption), so
        # a clipped RED makes the RED/NIR ratio look wrong.
        # REJECT the capture entirely — do not append to the fit data.
        # ─────────────────────────────────────────────────────────
        if mean_red >= SAT_CEILING:
            print()
            print("  !! CAPTURE REJECTED — RED CHANNEL SATURATED !!")
            print(f"     RED = {mean_red:.1f} (limit: < {SAT_CEILING})")
            print("     Move to SHADE or use a DARKER target.")
            print("     This sample has NOT been saved.")
            print()
            continue   # <-- discard, do not append

        if mean_nir >= SAT_CEILING:
            print()
            print("  !! CAPTURE REJECTED — NIR CHANNEL SATURATED !!")
            print(f"     NIR = {mean_nir:.1f} (limit: < {SAT_CEILING})")
            print("     Move to shade.")
            print("     This sample has NOT been saved.")
            print()
            continue   # <-- discard, do not append

        # Non-saturated: accept this capture
        captures_red.append(mean_red)
        captures_nir.append(mean_nir)

        sat_r = mean_red / 255 * 100
        sat_n = mean_nir / 255 * 100
        print(f"     RED {sat_r:.0f}%  NIR {sat_n:.0f}%  saturation — OK")
        print(f"  Capture #{len(captures_red)} ACCEPTED")

        # SPREAD CHECK
        # Warn (but do not reject) if valid captures cluster too closely.
        if len(captures_red) >= 2:
            red_spread = max(captures_red) - min(captures_red)
            if red_spread < 30:
                print()
                print("  !! WARNING: VALID CAPTURES TOO SIMILAR !!")
                print(f"     RED spread = {red_spread:.1f} ADU across valid captures (need > 30)")
                print("     Next capture at a clearly different brightness level.")
                print("     Tip: partially shade the target with your hand.")
                print()

    # ----------------------------------------
    # S: fit and save
    # ----------------------------------------
    if key == ord("s"):

        if len(captures_red) < 2:
            print(
                f"  Need at least 2 VALID captures "
                f"(currently {len(captures_red)}) — keep shooting."
            )
            continue

        # ── ORIGIN-CONSTRAINED FIT ────────────────────────────────
        #
        # We want: nir_corrected = gain * nir_raw
        # (offset is FORCED to zero — see module docstring)
        #
        # Closed-form ordinary least squares through the origin:
        #   gain = Σ(red_i · nir_i) / Σ(nir_i²)
        #
        # This is the unbiased estimator of the slope when the
        # regression is constrained to pass through (0, 0).
        # It is equivalent to np.linalg.lstsq with no intercept column.
        #
        # Previous bug: np.polyfit(nir, red, 1) fit a FREE intercept,
        # which absorbed sensor offset noise and saturated-point error
        # into a large offset (~177 ADU), collapsing NDVI to near zero.
        # ─────────────────────────────────────────────────────────

        nir_arr = np.array(captures_nir)
        red_arr = np.array(captures_red)

        gain   = float(np.dot(nir_arr, red_arr) / np.dot(nir_arr, nir_arr))
        offset = 0.0

        # Sanity check: residuals of the origin-constrained fit
        predicted  = gain * nir_arr
        residuals  = red_arr - predicted
        rmse       = float(np.sqrt(np.mean(residuals ** 2)))

        print()
        print(f"  Origin-constrained fit (offset=0, physically enforced):")
        print(f"    gain   = {gain:.4f}")
        print(f"    RMSE   = {rmse:.2f} ADU  (from {len(captures_red)} valid captures)")
        print()

        if rmse > 15.0:
            print("  !! WARNING: RMSE > 15 ADU — fit quality is poor.")
            print("     Consider more captures across a wider brightness range.")
            print()

        payload = {
            "gain":           gain,
            "offset":         offset,
            "n_samples":      len(captures_red),
            "mean_red":       float(np.mean(captures_red)),
            "mean_nir":       float(np.mean(captures_nir)),
            "rmse_adu":       rmse,
            "raw_red":        captures_red,
            "raw_nir":        captures_nir,
            "awb_gains_rgb":  list(awb_gains),
            "exposure_rgb":   exposure_rgb,
            "gain_rgb":       gain_rgb,
            "exposure_noir":  exposure_noir,
            "gain_noir":      gain_noir,
        }

        with open(INTENSITY_CAL_PATH, "w") as f:
            json.dump(payload, f, indent=2)

        print("INTENSITY CALIBRATION SAVED")
        print(f"  → {INTENSITY_CAL_PATH}")
        print(f"  gain={gain:.4f}  offset=0.0 (forced)")
        print(f"  rmse={rmse:.2f} ADU")
        print(f"  awb_gains_rgb={awb_gains[0]:.3f},{awb_gains[1]:.3f}")
        print(f"  exposure_rgb={exposure_rgb} us  gain_rgb={gain_rgb:.3f}")
        print(f"  exposure_noir={exposure_noir} us  gain_noir={gain_noir:.3f}")
        print()
        break

# ==========================================
# CLEANUP
# ==========================================

rgb_cam.stop()
noir_cam.stop()
cv2.destroyAllWindows()

