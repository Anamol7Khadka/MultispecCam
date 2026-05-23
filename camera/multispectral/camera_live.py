# camera_live.py
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

from picamera2 import Picamera2
from linuxpy.video.device import Device

import cv2
import numpy as np
import time
import threading
import datetime

from config import *
from utils import *

PROCESS_W = 640
PROCESS_H = 480

# ── Snapshot config ───────────────────────────────────────────────────────────
SNAPSHOT_DIR    = "snapshots"
FRAMES_PER_SNAP = 3          # number of frames captured per keypress per window

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

snap_buffers    = {"ndvi": [], "cwsi": [], "plants": []}
capturing       = False
frames_captured = 0
snap_stamp      = ""
# ─────────────────────────────────────────────────────────────────────────────

print("Loading homography...")
H = np.load(HOMOGRAPHY_NOIR_PATH)
print("Homography loaded")

intensity_cal = load_intensity_calibration(INTENSITY_CAL_PATH)

if intensity_cal == (1.0, 0.0):
    print("No intensity calibration found — run calibrate_intensity.py")
else:
    gain, offset = intensity_cal
    print(f"Intensity calibration loaded (gain={gain:.4f}  offset={offset:.2f})")

rgb_cam = Picamera2(RGB_CAM_ID)
rgb_cam.configure(
    rgb_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE},
        buffer_count=2
    )
)
rgb_cam.start()

noir_cam = Picamera2(NOIR_CAM_ID)
noir_cam.configure(
    noir_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE},
        buffer_count=2
    )
)
noir_cam.start()

thermal_frame_lock   = threading.Lock()
latest_thermal_color = None
latest_thermal_gray  = None


def thermal_thread():

    global latest_thermal_color, latest_thermal_gray

    dev = Device.from_id(THERMAL_DEV_ID)
    dev.open()

    for frame in dev:

        data = bytes(frame)
        img  = np.frombuffer(data, dtype=np.uint8)

        try:
            img = img.reshape((THERMAL_RAW_HEIGHT, THERMAL_RAW_WIDTH, 2))
        except ValueError:
            continue

        y_channel = img[:, :, 0]
        bgr       = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)

        _, thermal_bgr = extract_thermal_frames(bgr)

        y_bottom  = y_channel[196:, :]
        y_thermal = cv2.rotate(y_bottom, cv2.ROTATE_90_COUNTERCLOCKWISE)

        thermal_resized = cv2.resize(thermal_bgr, (PROCESS_W, PROCESS_H))

        y_resized = cv2.resize(
            y_thermal,
            (PROCESS_W, PROCESS_H),
            interpolation=cv2.INTER_LINEAR
        )

        colored = cv2.applyColorMap(y_resized, THERMAL_COLORMAP)

        with thermal_frame_lock:
            latest_thermal_color = colored.copy()
            latest_thermal_gray  = y_resized.copy()

    dev.close()


t = threading.Thread(target=thermal_thread, daemon=True)
t.start()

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
print("NoIR ColourGains=(1.000, 1.000)")

time.sleep(2)

for _ in range(10):
    rgb_cam.capture_array()
    noir_cam.capture_array()

meta_rgb     = rgb_cam.capture_metadata()
exposure_rgb = int(meta_rgb.get("ExposureTime",  20000))
gain_rgb     = float(meta_rgb.get("AnalogueGain", 1.0))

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

print(f"AE locked — RGB  ExposureTime={exposure_rgb}  Gain={gain_rgb:.3f}")
print(f"AE locked — NoIR ExposureTime={exposure_noir}  Gain={gain_noir:.3f}")

time.sleep(1)

ndvi_ema = EMASmooth(alpha=0.25)
cwsi_ema = EMASmooth(alpha=0.25)

fps         = 0.0
frame_count = 0
t_fps_start = time.time()

print()
print("===================================")
print("LIVE MULTISPECTRAL STARTED")
print("S   = CAPTURE 3 FRAMES PER WINDOW")
print("ESC = EXIT")
print("===================================")

while True:

    try:

        rgb  = rgb_cam.capture_array()
        rgb  = cv2.cvtColor(rgb,  cv2.COLOR_RGB2BGR)

        noir = noir_cam.capture_array()
        noir = cv2.cvtColor(noir, cv2.COLOR_RGB2BGR)

        rgb_small  = cv2.resize(rgb,  (PROCESS_W, PROCESS_H))
        noir_small = cv2.resize(noir, (PROCESS_W, PROCESS_H))

        aligned_noir = cv2.warpPerspective(
            noir_small, H, (PROCESS_W, PROCESS_H)
        )

        raw_mask = create_plant_mask(rgb_small, aligned_noir)

        mask_area  = np.sum(raw_mask > 0)
        frame_area = raw_mask.shape[0] * raw_mask.shape[1]
        occupancy  = mask_area / (frame_area + 1e-6)

        if occupancy < 0.015:
            min_area = 350
        elif occupancy < 0.035:
            min_area = 700
        elif occupancy < 0.08:
            min_area = 1400
        else:
            min_area = 2600

        plant_mask = refine_plant_mask(raw_mask, min_area=min_area)

        kernel     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        plant_mask = cv2.dilate(plant_mask, kernel, iterations=1)

        h_mask, w_mask = plant_mask.shape
        border         = int(w_mask * 0.025)

        plant_mask[:, :border]  = 0
        plant_mask[:, -border:] = 0

        plant_mask = refine_plant_mask(plant_mask, min_area=min_area)

        confidence = compute_confidence(plant_mask)

        contour_view = draw_plant_contours(rgb_small, plant_mask)

        ndvi_img, ndvi_raw = compute_ndvi(
            rgb_small,
            aligned_noir,
            plant_mask,
            intensity_cal=intensity_cal
        )

        ndvi_smooth = ndvi_ema.update(ndvi_raw)

        with thermal_frame_lock:
            t_color = latest_thermal_color
            t_gray  = latest_thermal_gray

        cwsi_img = None

        if t_gray is not None:

            cwsi_img, cwsi_raw = compute_cwsi(t_gray, plant_mask)
            cwsi_smooth        = cwsi_ema.update(cwsi_raw)

            texture = compute_thermal_texture(t_gray, plant_mask)

            cv2.putText(
                cwsi_img,
                f"TEX  {texture:.3f}",
                (15, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                cwsi_img,
                f"CONF {confidence:.2f}",
                (15, 89),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("CWSI", cwsi_img)

        cv2.putText(
            ndvi_img,
            f"EMA  {ndvi_smooth:.3f}",
            (15, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            ndvi_img,
            f"CONF {confidence:.2f}",
            (15, 89),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        frame_count += 1
        elapsed      = time.time() - t_fps_start

        if elapsed >= 1.0:
            fps         = frame_count / elapsed
            frame_count = 0
            t_fps_start = time.time()

        h_cv, w_cv = contour_view.shape[:2]

        cv2.putText(
            contour_view,
            f"FPS: {fps:.1f}",
            (w_cv - 110, h_cv - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3
        )

        cv2.putText(
            contour_view,
            f"FPS: {fps:.1f}",
            (w_cv - 110, h_cv - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            contour_view,
            f"CONF {confidence:.2f}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            3
        )

        cv2.putText(
            contour_view,
            f"CONF {confidence:.2f}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            1
        )

        cv2.imshow("PLANTS", contour_view)
        cv2.imshow("NDVI",   ndvi_img)

        # ── Collect frames into buffers while capturing ───────────────────
        if capturing:
            snap_buffers["ndvi"].append(ndvi_img.copy())
            snap_buffers["plants"].append(contour_view.copy())
            if cwsi_img is not None:
                snap_buffers["cwsi"].append(cwsi_img.copy())

            frames_captured += 1

            if frames_captured >= FRAMES_PER_SNAP:
                for window, frames in snap_buffers.items():
                    for i, frame in enumerate(frames):
                        fname = os.path.join(
                            SNAPSHOT_DIR,
                            f"{snap_stamp}_{window}_f{i + 1}.png"
                        )
                        cv2.imwrite(fname, frame)

                total = sum(len(v) for v in snap_buffers.values())
                print(f"[SNAP] Saved {total} images  →  {SNAPSHOT_DIR}/{snap_stamp}_*.png")

                snap_buffers    = {"ndvi": [], "cwsi": [], "plants": []}
                capturing       = False
                frames_captured = 0

        # ── Keypress handling ─────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('s'), ord('S')):
            if not capturing:
                snap_stamp      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_buffers    = {"ndvi": [], "cwsi": [], "plants": []}
                frames_captured = 0
                capturing       = True
                print(f"[SNAP] Capturing {FRAMES_PER_SNAP} frames per window...")

        elif key == 27:     # ESC
            break

    except Exception as e:
        print(f"LOOP ERROR: {type(e).__name__}: {e}")
        time.sleep(0.5)

rgb_cam.stop()
noir_cam.stop()
cv2.destroyAllWindows()