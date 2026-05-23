#utils.py
import cv2
import numpy as np
import json
import os

from config import *


def compute_homography(rgb, noir):

    gray_rgb  = cv2.cvtColor(rgb,  cv2.COLOR_BGR2GRAY)
    gray_noir = cv2.cvtColor(noir, cv2.COLOR_BGR2GRAY)

    orb       = cv2.ORB_create(nfeatures=3000)
    kp1, des1 = orb.detectAndCompute(gray_rgb,  None)
    kp2, des2 = orb.detectAndCompute(gray_noir, None)

    if des1 is None or des2 is None:
        return np.eye(3, dtype=np.float32)

    bf      = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    if len(matches) < 10:
        return np.eye(3, dtype=np.float32)

    matches = sorted(matches, key=lambda x: x.distance)[:200]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)

    return H if H is not None else np.eye(3, dtype=np.float32)


def load_intensity_calibration(path):

    if not os.path.exists(path):
        return (1.0, 0.0)

    with open(path, "r") as f:
        data = json.load(f)

    return float(data.get("gain", 1.0)), float(data.get("offset", 0.0))


def extract_thermal_frames(thermal_bgr):

    top     = thermal_bgr[:196, :]
    bottom  = thermal_bgr[196:, :]
    thermal = cv2.rotate(bottom, cv2.ROTATE_90_COUNTERCLOCKWISE)

    return top, thermal


# Border margin shared between create_plant_mask and compute_ndvi
_BORDER_PX = 50


def create_plant_mask(rgb, noir_aligned):

    red = rgb[:, :, 2].astype(np.float32)
    nir = cv2.cvtColor(
        noir_aligned, cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    red_blur = cv2.GaussianBlur(red, (7, 7), 0)
    nir_blur = cv2.GaussianBlur(nir, (7, 7), 0)

    spectral_diff  = nir_blur - red_blur
    spectral_ratio = nir_blur / (red_blur + 1e-6)

    diff_u8 = cv2.normalize(
        spectral_diff, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    otsu_val, _ = cv2.threshold(
        diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    diff_mask = (diff_u8 > max(otsu_val - 10, 5)).astype(np.uint8) * 255

    # FIX: Lowered ratio threshold 1.05→1.02 and abs_diff 10→7
    # Unhealthy/stressed plants have weaker NIR response so original
    # thresholds were excluding valid (but stressed) plant pixels,
    # causing the fragmentation seen in output.
    ratio_mask    = (spectral_ratio > 1.02).astype(np.uint8) * 255
    abs_diff_mask = (spectral_diff  >  7.0).astype(np.uint8) * 255

    ratio_mask    = cv2.bitwise_and(ratio_mask, abs_diff_mask)
    spectral_mask = cv2.bitwise_and(diff_mask,  ratio_mask)

    lab        = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB)
    a_centered = lab[:, :, 1].astype(np.float32) - 128.0

    # Original green path — kept exactly as-is
    # FIX: Lowered spectral_ratio gate 1.2→1.1 for stressed/pale leaves
    green_path = (
        (a_centered     < -10.0) &
        (spectral_ratio >   1.1) &
        (nir_blur       >  50.0) &
        (red_blur       >  20.0)
    ).astype(np.uint8) * 255

    # FIX: Additional path for yellowing/stressed plant tissue.
    # Unhealthy leaves shift toward yellow-green (a_centered near 0 or
    # slightly positive) while still showing NIR > RED due to cell
    # structure — this catches them without accepting sky/background.
    stressed_path = (
        (a_centered     < 5.0)  &   # yellowing but not pure background
        (spectral_ratio > 1.02) &
        (spectral_diff  > 5.0)  &
        (nir_blur       > 40.0) &
        (red_blur       > 15.0)
    ).astype(np.uint8) * 255

    combined = cv2.bitwise_or(spectral_mask, green_path)
    combined = cv2.bitwise_or(combined,      stressed_path)

    # FIX: Elliptical kernel + 2 close iterations instead of square+1.
    # Stressed plants have spectral gaps between leaves (wilting, curl)
    # that a single square close pass doesn't bridge.
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_open  = np.ones((5, 5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  kernel_open,  iterations=1)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # FIX: Increased border from 40→50 px to cut more lens-edge noise
    b = _BORDER_PX
    combined[:b,  :]  = 0
    combined[-b:, :]  = 0
    combined[:,  :b]  = 0
    combined[:, -b:]  = 0

    return combined


def reject_non_plant(mask, rgb):

    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # NOTE: Yellow/orange hues (15–35) are intentionally NOT rejected here.
    # The plant under test is stressed/unhealthy and its leaves may shift
    # toward yellow-brown. Rejecting those hues would mask real plant tissue.
    non_plant   = (((hue < 15) | (hue > 95)) & (sat > 80)).astype(np.uint8) * 255
    pitch_black = (val < 15).astype(np.uint8) * 255
    specular_bg = ((val > 230) & (sat < 25)).astype(np.uint8) * 255

    # FIX: Tightened skin_tone gate so it's less likely to swallow
    # stressed yellow-orange leaf tissue near skin hue range.
    skin_tone   = (
        (hue > 3) & (hue < 14) &   # narrower than before (was < 20)
        (sat > 50) &                 # higher sat floor (was 40)
        (val > 60) & (val < 220)
    ).astype(np.uint8) * 255

    reject = cv2.bitwise_or(non_plant,   pitch_black)
    reject = cv2.bitwise_or(reject,      specular_bg)
    reject = cv2.bitwise_or(reject,      skin_tone)

    kernel = np.ones((5, 5), np.uint8)
    reject = cv2.dilate(reject, kernel, iterations=2)

    return cv2.bitwise_and(mask, cv2.bitwise_not(reject))


def refine_plant_mask(mask, min_area=600):
    # FIX: Reduced min_area 800→600. Stressed plants produce smaller
    # detectable clusters (wilted, partial coverage) that were being
    # dropped entirely by the original threshold.

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    refined = np.zeros_like(mask)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        # FIX: Skip solidity filter for large contours.
        # A branchy/wilted plant naturally has a jagged silhouette and
        # low convex-hull solidity. The original blanket 0.25 threshold
        # was discarding the largest (most valid) contours.
        if area > 2500:
            cv2.drawContours(refined, [cnt], -1, 255, -1)
            continue

        hull      = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity  = area / (hull_area + 1e-6)

        # Small contours still filtered, but with a slightly looser gate
        if solidity < 0.20:   # was 0.25
            continue

        cv2.drawContours(refined, [cnt], -1, 255, -1)

    return refined


def draw_plant_contours(rgb, mask):

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    output = rgb.copy()

    for cnt in contours:
        if cv2.contourArea(cnt) >= 600:   # matches new min_area
            cv2.drawContours(output, [cnt], -1, (0, 255, 0), 2)

    return output


NIR_RED_XTALK = 0.07

def compute_ndvi(rgb, noir, plant_mask, intensity_cal=None):

    red = rgb[:, :, 2].astype(np.float32)
    nir = noir.astype(np.float32).mean(axis=2)

    if intensity_cal is not None:
        gain, offset = intensity_cal
        nir = nir * gain + offset

    nir = np.clip(nir, 0, 255)

    red = np.clip(red - NIR_RED_XTALK * nir, 0, 255)

    brightness      = nir + red
    brightness_gate = (brightness > 40).astype(np.uint8) * 255

    ndvi = (nir - red) / (nir + red + 1e-6)
    ndvi = np.clip(ndvi, -1, 1)

    # FIX: Lower vegetation gate 0.12→0.08.
    # Unhealthy plants have depressed NDVI (0.15–0.35 range). The original
    # 0.12 floor was clipping the lower end of stressed-but-real plant pixels
    # and contributing to the fragmented mask. Calculation formula unchanged.
    vegetation_gate = (ndvi > 0.08).astype(np.uint8) * 255

    # FIX: Belt-and-suspenders border enforcement directly in compute_ndvi.
    # plant_mask already has border zeroed from create_plant_mask, but if
    # the mask arrives from another code path this ensures edge pixels
    # (lens vignette / chromatic aberration) never contaminate the reading.
    b = _BORDER_PX
    border_gate = np.ones_like(vegetation_gate) * 255
    border_gate[:b,  :]  = 0
    border_gate[-b:, :]  = 0
    border_gate[:,  :b]  = 0
    border_gate[:, -b:]  = 0

    final_mask = cv2.bitwise_and(plant_mask,    vegetation_gate)
    final_mask = cv2.bitwise_and(final_mask,    brightness_gate)
    final_mask = cv2.bitwise_and(final_mask,    border_gate)

    ndvi_u8    = ((ndvi + 1) / 2 * 255).astype(np.uint8)
    ndvi_color = cv2.applyColorMap(ndvi_u8, NDVI_COLORMAP)

    ndvi_color[final_mask == 0] = 0

    values    = ndvi[final_mask > 0]
    mean_ndvi = float(np.median(values)) if len(values) > 0 else 0.0

    cv2.putText(
        ndvi_color, f"NDVI {mean_ndvi:.3f}",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )

    return ndvi_color, mean_ndvi


def compute_cwsi(thermal_gray, plant_mask):
    # ── Completely unchanged ──────────────────────────────────────────────

    temp = thermal_gray.astype(np.float32)

    resized_mask = cv2.resize(
        plant_mask,
        (thermal_gray.shape[1], thermal_gray.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    plant_px = temp[resized_mask > 0]

    if len(plant_px) < 100:
        blank = np.zeros(
            (thermal_gray.shape[0], thermal_gray.shape[1], 3),
            dtype=np.uint8
        )
        return blank, 0.0

    ring_kernel = np.ones((35, 35), np.uint8)
    expanded    = cv2.dilate(resized_mask, ring_kernel, iterations=1)
    bg_ring     = cv2.subtract(expanded, resized_mask)
    bg_px       = temp[bg_ring > 0]

    if len(bg_px) < 50:
        bg_px = temp[resized_mask == 0]

    all_px    = temp.ravel()
    scene_q25 = float(np.percentile(all_px, 25))
    scene_q75 = float(np.percentile(all_px, 75))
    scene_iqr = scene_q75 - scene_q25 + 1e-6

    plant_median = float(np.median(plant_px))
    bg_median    = float(np.median(bg_px)) if len(bg_px) > 50 else float(np.mean(all_px))

    thermal_contrast = (plant_median - bg_median) / scene_iqr

    canopy_mean = float(np.mean(plant_px))
    canopy_std  = float(np.std(plant_px))
    canopy_cv   = canopy_std / (canopy_mean + 1e-6)

    outdoor_conf = float(np.clip((scene_iqr - 10.0) / 30.0, 0.0, 1.0))

    contrast_stress = float(np.clip((thermal_contrast + 0.4) / 1.2, 0.0, 1.0))
    cv_stress       = float(np.clip((canopy_cv - 0.08) / 0.22,      0.0, 1.0))

    w_contrast = 0.15 + 0.45 * outdoor_conf
    w_cv       = 1.0  - w_contrast

    stress = float(np.clip(
        w_contrast * contrast_stress + w_cv * cv_stress, 0.0, 1.0
    ))

    normalized = np.clip((temp - scene_q25) / (scene_iqr + 1e-6), 0, 1)
    cwsi_u8    = (normalized * 255).astype(np.uint8)
    cwsi_color = cv2.applyColorMap(cwsi_u8, THERMAL_COLORMAP)

    bg_region = (resized_mask == 0)
    cwsi_color[bg_region] = (
        cwsi_color[bg_region].astype(np.float32) * 0.35
    ).astype(np.uint8)

    cv2.putText(
        cwsi_color, f"CWSI {stress:.3f}",
        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )

    return cwsi_color, stress


def compute_confidence(plant_mask):
    # ── Completely unchanged ──────────────────────────────────────────────

    total_px = plant_mask.shape[0] * plant_mask.shape[1]
    plant_px = int(np.sum(plant_mask > 0))

    if plant_px < 50:
        return 0.0

    coverage_conf = float(np.clip((plant_px / total_px) / 0.05, 0.0, 1.0))

    contours, _ = cv2.findContours(
        plant_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return 0.0

    largest         = max(cv2.contourArea(c) for c in contours)
    contiguity_conf = float(largest / (plant_px + 1e-6))
    count_conf      = float(np.clip((plant_px - 500) / 4500, 0.0, 1.0))

    return round(coverage_conf * contiguity_conf * count_conf, 3)


def compute_thermal_texture(thermal_gray, plant_mask):
    # ── Completely unchanged ──────────────────────────────────────────────

    temp = thermal_gray.astype(np.float32)

    resized_mask = cv2.resize(
        plant_mask,
        (thermal_gray.shape[1], thermal_gray.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    plant_px = temp[resized_mask > 0]

    if len(plant_px) < 100:
        return 0.0

    grad_x   = cv2.Sobel(temp, cv2.CV_32F, 1, 0, ksize=3)
    grad_y   = cv2.Sobel(temp, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    canopy_mean  = float(np.mean(plant_px))
    edge_density = float(
        np.mean(grad_mag[resized_mask > 0]) / (canopy_mean + 1e-6)
    )

    return round(edge_density, 4)


class EMASmooth:
    # ── Completely unchanged ──────────────────────────────────────────────

    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.value = None

    def update(self, new_val):
        if self.value is None:
            self.value = new_val
        else:
            self.value = self.alpha * new_val + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None

