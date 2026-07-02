# histogram_analyzer.py
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

from picamera2 import Picamera2
from linuxpy.video.device import Device

import cv2
import numpy as np
import time
import threading
import datetime
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from utils import (
    load_intensity_calibration,
    extract_thermal_frames,
    create_plant_mask,
    refine_plant_mask,
    draw_plant_contours,
)

# ─── Configuration ────────────────────────────────────────────────────────────
RGB_CAM_ID     = 1
NOIR_CAM_ID    = 0
THERMAL_DEV_ID = 16

CAPTURE_W    = 1280
CAPTURE_H    = 960
CAPTURE_SIZE = (CAPTURE_W, CAPTURE_H)

THERMAL_RAW_WIDTH  = 256
THERMAL_RAW_HEIGHT = 392

HOMOGRAPHY_NOIR_PATH = "homography_noir.npy"
INTENSITY_CAL_PATH   = "intensity_cal.json"

THERMAL_COLORMAP  = cv2.COLORMAP_INFERNO
AWB_SETTLE_FRAMES = 20

PROCESS_W = 640
PROCESS_H = 480
# ──────────────────────────────────────────────────────────────────────────────

print("Loading homography...")
H = np.load(HOMOGRAPHY_NOIR_PATH)
print("Homography loaded")

intensity_cal = load_intensity_calibration(INTENSITY_CAL_PATH)
if intensity_cal == (1.0, 0.0):
    print("No intensity calibration found")
else:
    gain, offset = intensity_cal
    print(f"Intensity calibration loaded (gain={gain:.4f}  offset={offset:.2f})")

# ─── Camera init ──────────────────────────────────────────────────────────────
rgb_cam = Picamera2(RGB_CAM_ID)
rgb_cam.configure(
    rgb_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE},
        buffer_count=2,
    )
)
rgb_cam.start()

noir_cam = Picamera2(NOIR_CAM_ID)
noir_cam.configure(
    noir_cam.create_preview_configuration(
        main={"size": CAPTURE_SIZE},
        buffer_count=2,
    )
)
noir_cam.start()

# ─── Thermal thread ───────────────────────────────────────────────────────────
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

        thermal_resized = cv2.resize(thermal_bgr, (PROCESS_W, PROCESS_H))  # noqa: F841

        y_resized = cv2.resize(
            y_thermal,
            (PROCESS_W, PROCESS_H),
            interpolation=cv2.INTER_LINEAR,
        )

        colored = cv2.applyColorMap(y_resized, THERMAL_COLORMAP)

        with thermal_frame_lock:
            latest_thermal_color = colored.copy()
            latest_thermal_gray  = y_resized.copy()

    dev.close()


t = threading.Thread(target=thermal_thread, daemon=True)
t.start()

# ─── AWB settle & lock ────────────────────────────────────────────────────────
print(f"Settling AWB ({AWB_SETTLE_FRAMES} frames)...")
for _ in range(AWB_SETTLE_FRAMES):
    rgb_cam.capture_array()

meta      = rgb_cam.capture_metadata()
awb_gains = meta.get("ColourGains", (1.5, 1.5))

rgb_cam.set_controls({"AwbEnable": False, "ColourGains": awb_gains})
noir_cam.set_controls({"AwbEnable": False, "ColourGains": (1.0, 1.0)})

print(f"AWB locked — RGB ColourGains=({awb_gains[0]:.3f}, {awb_gains[1]:.3f})")
print("NoIR ColourGains=(1.000, 1.000)")
time.sleep(2)

# ─── AE settle & lock ─────────────────────────────────────────────────────────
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


# ─── Histogram builder ────────────────────────────────────────────────────────
def create_comprehensive_histogram(
    rgb_orig, noir_orig, aligned_noir, plant_mask, thermal_gray=None
):
    """
    Build a multi-panel histogram figure covering:
      • RGB  (original + per-channel + masked)
      • NoIR (original + per-channel + aligned)
      • Thermal (grayscale + colormap + plant-only + stats)
      • Comparative panel (mask, Red/NIR overlay, equalization, CDF, overall stats)

    Returns the figure rendered as a BGR OpenCV image.
    """
    fig = plt.figure(figsize=(20, 12))
    gs  = GridSpec(4, 5, figure=fig, hspace=0.35, wspace=0.35)
    fig.suptitle(
        "Multispectral Histogram Analysis – Before & After Filtering",
        fontsize=18, fontweight="bold", y=0.98,
    )

    channel_colors = {"b": "blue", "g": "green", "r": "red"}

    # ── Row 0 : RGB ──────────────────────────────────────────────────────────

    # Original image
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(cv2.cvtColor(rgb_orig, cv2.COLOR_BGR2RGB))
    ax.set_title("RGB Original", fontsize=12, fontweight="bold")
    ax.axis("off")

    # Grayscale histogram – before
    rgb_gray = cv2.cvtColor(rgb_orig, cv2.COLOR_BGR2GRAY)
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(rgb_gray.ravel(), 256, [0, 256], color="gray", alpha=0.8, edgecolor="black")
    ax.set_title("RGB Grayscale Histogram (Before)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.3, linestyle="--")

    # Per-channel histogram – before
    ax = fig.add_subplot(gs[0, 2])
    for idx, (ch, col) in enumerate(channel_colors.items()):
        hist = cv2.calcHist([rgb_orig], [idx], None, [256], [0, 256])
        ax.plot(hist, color=col, alpha=0.7, linewidth=2, label=ch.upper())
    ax.set_title("RGB Color Channels (Before)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle="--")

    # Masked image
    rgb_masked = rgb_orig.copy()
    rgb_masked[plant_mask == 0] = 0
    ax = fig.add_subplot(gs[0, 3])
    ax.imshow(cv2.cvtColor(rgb_masked, cv2.COLOR_BGR2RGB))
    ax.set_title("RGB After Plant Mask", fontsize=12, fontweight="bold")
    ax.axis("off")

    # Masked grayscale histogram – after
    rgb_gray_masked  = cv2.cvtColor(rgb_masked, cv2.COLOR_BGR2GRAY)
    plant_pixels_rgb = rgb_gray_masked[plant_mask > 0]
    ax = fig.add_subplot(gs[0, 4])
    if len(plant_pixels_rgb) > 0:
        ax.hist(plant_pixels_rgb, 256, [0, 256],
                color="green", alpha=0.8, edgecolor="darkgreen")
    ax.set_title("RGB Plant Pixels Only (After)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.3, linestyle="--")

    # ── Row 1 : NoIR ─────────────────────────────────────────────────────────

    # Original image
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(cv2.cvtColor(noir_orig, cv2.COLOR_BGR2RGB))
    ax.set_title("NoIR Original", fontsize=12, fontweight="bold")
    ax.axis("off")

    # Grayscale histogram – before
    noir_gray = cv2.cvtColor(noir_orig, cv2.COLOR_BGR2GRAY)
    ax = fig.add_subplot(gs[1, 1])
    ax.hist(noir_gray.ravel(), 256, [0, 256],
            color="darkred", alpha=0.8, edgecolor="black")
    ax.set_title("NoIR Grayscale Histogram (Before)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.3, linestyle="--")

    # Per-channel histogram – before
    ax = fig.add_subplot(gs[1, 2])
    for idx, (ch, col) in enumerate(channel_colors.items()):
        hist = cv2.calcHist([noir_orig], [idx], None, [256], [0, 256])
        ax.plot(hist, color=col, alpha=0.7, linewidth=2, label=ch.upper())
    ax.set_title("NoIR Color Channels (Before)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle="--")

    # Aligned image
    ax = fig.add_subplot(gs[1, 3])
    ax.imshow(cv2.cvtColor(aligned_noir, cv2.COLOR_BGR2RGB))
    ax.set_title("NoIR After Alignment", fontsize=12, fontweight="bold")
    ax.axis("off")

    # Aligned grayscale histogram – after
    noir_aligned_gray = cv2.cvtColor(aligned_noir, cv2.COLOR_BGR2GRAY)
    ax = fig.add_subplot(gs[1, 4])
    ax.hist(noir_aligned_gray.ravel(), 256, [0, 256],
            color="maroon", alpha=0.8, edgecolor="black")
    ax.set_title("NoIR Aligned Histogram (After)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.grid(True, alpha=0.3, linestyle="--")

    # ── Row 2 : Thermal ───────────────────────────────────────────────────────

    if thermal_gray is not None:
        # Raw grayscale image
        ax = fig.add_subplot(gs[2, 0])
        ax.imshow(thermal_gray, cmap="gray")
        ax.set_title("Thermal Grayscale", fontsize=12, fontweight="bold")
        ax.axis("off")

        # Full-image histogram
        ax = fig.add_subplot(gs[2, 1])
        ax.hist(thermal_gray.ravel(), 256, [0, 256],
                color="purple", alpha=0.8, edgecolor="black")
        ax.set_title("Thermal Histogram (All Pixels)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Intensity", fontsize=9)
        ax.set_ylabel("Frequency",  fontsize=9)
        ax.set_xlim([0, 256])
        ax.grid(True, alpha=0.3, linestyle="--")

        # False-colour render
        thermal_colored = cv2.applyColorMap(thermal_gray, cv2.COLORMAP_JET)
        ax = fig.add_subplot(gs[2, 2])
        ax.imshow(cv2.cvtColor(thermal_colored, cv2.COLOR_BGR2RGB))
        ax.set_title("Thermal Colour Map", fontsize=12, fontweight="bold")
        ax.axis("off")

        # Plant-only histogram
        thermal_plant_pixels = thermal_gray[plant_mask > 0]
        ax = fig.add_subplot(gs[2, 3])
        if len(thermal_plant_pixels) > 0:
            ax.hist(thermal_plant_pixels, 256, [0, 256],
                    color="orange", alpha=0.8, edgecolor="darkorange")
        ax.set_title("Thermal Plant Pixels Only", fontsize=11, fontweight="bold")
        ax.set_xlabel("Intensity", fontsize=9)
        ax.set_ylabel("Frequency",  fontsize=9)
        ax.set_xlim([0, 256])
        ax.grid(True, alpha=0.3, linestyle="--")

        # Thermal statistics text box
        mean_tp = np.mean(thermal_plant_pixels) if len(thermal_plant_pixels) > 0 else 0.0
        std_tp  = np.std(thermal_plant_pixels)  if len(thermal_plant_pixels) > 0 else 0.0
        stats_text = (
            f"\nTHERMAL STATISTICS\n\n"
            f"All Pixels:\n"
            f"  Mean: {np.mean(thermal_gray):.2f}\n"
            f"  Std:  {np.std(thermal_gray):.2f}\n"
            f"  Min:  {np.min(thermal_gray):.0f}\n"
            f"  Max:  {np.max(thermal_gray):.0f}\n\n"
            f"Plant Pixels:\n"
            f"  Count: {len(thermal_plant_pixels)}\n"
            f"  Mean:  {mean_tp:.2f}\n"
            f"  Std:   {std_tp:.2f}"
        )
        ax = fig.add_subplot(gs[2, 4])
        ax.axis("off")
        ax.text(
            0.1, 0.5, stats_text,
            fontsize=10, family="monospace", verticalalignment="center",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )
    else:
        # No thermal data – leave row 2 empty with a notice
        ax = fig.add_subplot(gs[2, :])
        ax.axis("off")
        ax.text(0.5, 0.5, "Thermal data not available",
                ha="center", va="center", fontsize=14, color="gray")

    # ── Row 3 : Comparative panel ─────────────────────────────────────────────

    # Plant mask
    ax = fig.add_subplot(gs[3, 0])
    ax.imshow(plant_mask, cmap="gray")
    ax.set_title("Plant Mask", fontsize=12, fontweight="bold")
    ax.axis("off")

    # RGB Red vs NoIR NIR-channel overlay
    ax = fig.add_subplot(gs[3, 1])
    ax.hist(rgb_orig[:, :, 2].ravel(), 256, [0, 256],
            color="red",     alpha=0.5, label="RGB Red",  edgecolor="darkred")
    ax.hist(aligned_noir[:, :, 2].ravel(), 256, [0, 256],
            color="darkred", alpha=0.5, label="NoIR NIR", edgecolor="black")
    ax.set_title("RGB Red vs NoIR NIR Channel", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle="--")

    # Histogram equalization – original vs equalised
    rgb_eq = cv2.equalizeHist(rgb_gray)
    ax = fig.add_subplot(gs[3, 2])
    ax.hist(rgb_gray.ravel(), 256, [0, 256],
            color="blue", alpha=0.7, label="Original")
    ax.hist(rgb_eq.ravel(), 256, [0, 256],
            color="cyan", alpha=0.7, label="Equalized")
    ax.set_title("Histogram Equalization (RGB)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Frequency",  fontsize=9)
    ax.set_xlim([0, 256])
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle="--")

    # Cumulative Distribution Function
    ax = fig.add_subplot(gs[3, 3])
    hist_rgb, _ = np.histogram(rgb_gray.ravel(), 256, [0, 256])
    cdf_rgb     = hist_rgb.cumsum()
    cdf_rgb_n   = cdf_rgb * hist_rgb.max() / cdf_rgb.max()
    ax.plot(cdf_rgb_n, color="blue", linewidth=2, label="RGB CDF")
    if thermal_gray is not None:
        hist_th, _ = np.histogram(thermal_gray.ravel(), 256, [0, 256])
        cdf_th     = hist_th.cumsum()
        cdf_th_n   = cdf_th * hist_th.max() / cdf_th.max()
        ax.plot(cdf_th_n, color="purple", linewidth=2, label="Thermal CDF")
    ax.set_title("Cumulative Distribution Function", fontsize=11, fontweight="bold")
    ax.set_xlabel("Intensity", fontsize=9)
    ax.set_ylabel("Cumulative Frequency", fontsize=9)
    ax.set_xlim([0, 256])
    ax.legend()
    ax.grid(True, alpha=0.3, linestyle="--")

    # Overall statistics text box
    mask_pixels  = int(np.sum(plant_mask > 0))
    total_pixels = plant_mask.shape[0] * plant_mask.shape[1]
    coverage     = mask_pixels / total_pixels * 100
    mean_rgb_after = (
        float(np.mean(rgb_gray_masked[plant_mask > 0]))
        if mask_pixels > 0 else 0.0
    )
    overall_text = (
        f"\nOVERALL STATISTICS\n\n"
        f"Image Size: {rgb_orig.shape[1]}x{rgb_orig.shape[0]}\n\n"
        f"Plant Coverage:\n"
        f"  Pixels:   {mask_pixels:,}\n"
        f"  Total:    {total_pixels:,}\n"
        f"  Coverage: {coverage:.2f}%\n\n"
        f"RGB Mean Intensity:\n"
        f"  Before: {np.mean(rgb_gray):.2f}\n"
        f"  After:  {mean_rgb_after:.2f}\n\n"
        f"NoIR Mean Intensity:\n"
        f"  Before: {np.mean(noir_gray):.2f}\n"
        f"  After:  {np.mean(noir_aligned_gray):.2f}"
    )
    ax = fig.add_subplot(gs[3, 4])
    ax.axis("off")
    ax.text(
        0.1, 0.5, overall_text,
        fontsize=10, family="monospace", verticalalignment="center",
        bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.5),
    )

    # ── Render figure → OpenCV BGR image ─────────────────────────────────────
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    img_bgr   = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return img_bgr


# ─── Main loop ────────────────────────────────────────────────────────────────
print()
print("═══════════════════════════════════════════════════")
print("    MULTISPECTRAL HISTOGRAM ANALYZER")
print("═══════════════════════════════════════════════════")
print("  SPACE = Generate & Display Histogram")
print("  S     = Save Current Histogram")
print("  ESC   = Exit")
print("═══════════════════════════════════════════════════")
print()

histogram_count   = 0
current_histogram = None

while True:
    try:
        # ── Capture ──────────────────────────────────────────────────────────
        rgb  = rgb_cam.capture_array()
        rgb  = cv2.cvtColor(rgb,  cv2.COLOR_RGB2BGR)

        noir = noir_cam.capture_array()
        noir = cv2.cvtColor(noir, cv2.COLOR_RGB2BGR)

        rgb_small  = cv2.resize(rgb,  (PROCESS_W, PROCESS_H))
        noir_small = cv2.resize(noir, (PROCESS_W, PROCESS_H))

        # ── Alignment ────────────────────────────────────────────────────────
        aligned_noir = cv2.warpPerspective(noir_small, H, (PROCESS_W, PROCESS_H))

        # ── Plant mask ───────────────────────────────────────────────────────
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

        # ── Thermal snapshot ─────────────────────────────────────────────────
        with thermal_frame_lock:
            t_gray = latest_thermal_gray

        # ── Live preview ─────────────────────────────────────────────────────
        preview = draw_plant_contours(rgb_small, plant_mask)
        cv2.putText(
            preview,
            "SPACE=Histogram  S=Save  ESC=Quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
        )
        cv2.imshow("LIVE PREVIEW", preview)

        if current_histogram is not None:
            cv2.imshow("HISTOGRAM ANALYSIS", current_histogram)

        # ── Key handling ─────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            print("Generating comprehensive histogram analysis...")
            current_histogram = create_comprehensive_histogram(
                rgb_small, noir_small, aligned_noir, plant_mask, t_gray
            )
            cv2.imshow("HISTOGRAM ANALYSIS", current_histogram)
            print("Histogram displayed!")

        elif key in (ord("s"), ord("S")):
            if current_histogram is not None:
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename  = f"histogram_{timestamp}.png"
                cv2.imwrite(filename, current_histogram)
                print(f"[SAVED] {filename}")
                histogram_count += 1
            else:
                print("[ERROR] No histogram to save – press SPACE first.")

        elif key == 27:  # ESC
            break

    except Exception as e:
        import traceback
        print(f"ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()
        time.sleep(0.5)

rgb_cam.stop()
noir_cam.stop()
cv2.destroyAllWindows()
print(f"\nHistogram analyzer closed. Total histograms saved: {histogram_count}")