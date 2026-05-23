import cv2

RGB_CAM_ID     = 0
NOIR_CAM_ID    = 1
THERMAL_DEV_ID = 16

CAPTURE_W    = 1280
CAPTURE_H    = 960
CAPTURE_SIZE = (CAPTURE_W, CAPTURE_H)

THERMAL_RAW_WIDTH  = 256
THERMAL_RAW_HEIGHT = 392

HOMOGRAPHY_NOIR_PATH  = "homography_noir.npy"
THERMAL_TRANSFER_PATH = "thermal_transfer.json"
INTENSITY_CAL_PATH    = "intensity_cal.json"

NDVI_COLORMAP    = cv2.COLORMAP_TURBO
THERMAL_COLORMAP = cv2.COLORMAP_INFERNO

# ==========================================
# AWB LOCK
# Frames to capture before locking AWB on
# the RGB camera.  Let the ISP's auto-white-
# balance algorithm settle on a stable gain
# before we freeze it, so every subsequent
# session uses the same red-channel scaling.
#
# WHY: Picamera2 runs AWB continuously.
# In a green plant scene it suppresses the
# red channel to "fix" the colour cast,
# which directly inflates NDVI.  Locking AWB
# after a short settling period gives a
# repeatable red-channel gain across sessions.
#
# IMPORTANT: calibrate_intensity.py uses the
# same constant so calibration and live
# capture are ALWAYS locked under identical
# conditions.  If you change this number,
# re-run calibrate_intensity.py.
# ==========================================
AWB_SETTLE_FRAMES = 20

