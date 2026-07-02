# Multispectral Camera System

A low-cost multispectral camera system for spectral and water stress imaging using Raspberry Pi and multiple camera modules.

## Overview

This project implements a real-time multispectral imaging system that combines:
- RGB Camera - Visible light imaging
- NoIR Camera (CSI 1) - Near-infrared imaging
- Thermal Camera - Thermal imaging for temperature mapping

The system supports:
- Geometric calibration and alignment
- Radiometric correction (dark, flat-field, vignetting)
- Temperature calibration
- NDVI (Normalized Difference Vegetation Index) computation
- Real-time processing and visualization

## Hardware Requirements

- Raspberry Pi 4B or later
- 2x CSI Camera modules:
  - 1x Raspberry Pi Camera Module (RGB)
  - 1x Raspberry Pi NoIR Camera Module (NoIR)
- 1x Thermal camera module with USB interface
- 3D-printed camera mount for rigid alignment
- Sufficient cooling/power supply for continuous operation

Installation

1. Clone the Repository
bash
git clone <repository-url>
cd camera


2. Create Virtual Environment
bash
python3 -m venv venv
source venv/bin/activate


 3. Install Dependenciesbash

pip install -r requirements.txt

Project Structure


camera/
├── camera.py                  # Main camera initialization script
├── multispectral/
│   ├── __init__.py
│   ├── config.py              # Hardware constants and calibration paths
│   ├── utils.py               # Core utility functions
│   ├── camera_live.py         # Real-time multispectral streaming
│   ├── calibrate.py           # Main calibration pipeline
│   ├── calibrate_geometric.py # Lens distortion and alignment calibration
│   ├── calibrate_radiometric.py # Dark/flat-field correction
│   ├── calibrate_temperature.py # Thermal calibration
│   ├── manual_thermal_calibrate.py # Interactive thermal calibration
│   └── calibration_data/
│       ├── H_noir.npy         # NoIR-to-RGB homography matrix
│       └── H_thermal.npy      # Thermal-to-RGB homography matrix
├── requirements.txt
└── README.md


## Configuration

All hardware constants and calibration paths are centralized in [multispectral/config.py](multispectral/config.py):

- **Camera Indices**: RGB_CAM_ID, NOIR_CAM_ID, THERMAL_DEV_ID
- **Capture Resolution**: CAPTURE_SIZE (640×480)
- **Thermal Dimensions**: THERMAL_RAW_WIDTH, THERMAL_RAW_HEIGHT
- **Physical Measurements**: Distances between camera lenses (in mm)
- **Calibration Directory**: Path to calibration data

## Usage

### Real-Time Streaming with Full Calibration
```bash
python multispectral/camera_live.py
```

Display modes (press key to toggle):
- `1` - Side-by-side: RGB | NoIR | Thermal
- `2` - Aligned overlay (RGB + thermal blend)
- `3` - NDVI map
- `4` - Temperature map
- `5` - Composite: RGB + NDVI contours + thermal
- `s` - Save current frame set to captures/
- `q` / `ESC` - Quit

Options:
```bash
python multispectral/camera_live.py --no-radiometric  # Skip radiometric correction
python multispectral/camera_live.py --no-thermal     # Disable thermal camera
```

### Calibration

Run the full calibration pipeline:
```bash
python multispectral/calibrate.py
```

Individual calibration steps:
```bash
python multispectral/calibrate_geometric.py    # Lens distortion & alignment
python multispectral/calibrate_radiometric.py  # Dark/flat-field correction
python multispectral/calibrate_temperature.py  # Thermal temperature mapping
python multispectral/manual_thermal_calibrate.py  # Interactive thermal tuning
```

## Calibration Pipeline

### 1. Geometric Calibration
- Lens distortion correction for all three cameras
- Point-based affine transformation estimation
- ECC (Enhanced Correlation Coefficient) refinement
- Multi-scale alignment optimization

### 2. Radiometric Correction
- Dark frame subtraction
- Flat-field correction
- Vignetting correction
- Per-camera sensitivity normalization

### 3. Temperature Calibration
- Thermal sensor linearity mapping
- Reference blackbody calibration
- Temperature-to-pixel value conversion

## Core Utilities

### Thermal Extraction
Extract and rotate calibration and thermal frames from raw thermal data.

### Affine Estimation
Compute affine transformations between cameras based on:
- Physical rig measurements (point-based)
- Feature detection (legacy fallback)
- ECC refinement for sub-pixel accuracy

### NDVI Computation
Normalized Difference Vegetation Index calculation from RGB and NoIR channels.

### Radiometric Helpers
Apply dark frame, flat-field, and vignetting corrections.

## Output

Processed frames and calibration data are saved to:
- `captures/` - Frame snapshots during streaming
- `calibration_data/` - Calibration matrices and correction data

## Dependencies

See [requirements.txt](requirements.txt) for complete list of Python dependencies.

Key packages:
- **picamera2** - Raspberry Pi camera interface
- **linuxpy** - Linux video device access
- **opencv-python** - Image processing
- **numpy** - Numerical operations

## Troubleshooting

### Camera Not Detected
- Ensure both CSI cameras are properly connected
- Run `raspi-config` to enable CSI interfaces
- Check camera connection order (RGB on CSI 0, NoIR on CSI 1)

### Thermal Camera Issues
- Verify USB connection and permissions
- Check `/dev/video*` device availability
- Run `v4l2-ctl --list-devices` to enumerate devices

### Calibration Problems
- Ensure adequate lighting for geometric calibration
- Use a uniform reference surface for radiometric calibration
- Run calibrations in order: geometric → radiometric → temperature

## License

[Add your license information here]

## Citation

If you use this project in research, please cite:
```
[Add citation information]
```

## Support & Issues

For issues, questions, or contributions, please [contact/submit issues to repository].



# Hi Hello

HikCamera: 
At first, run 
    v4l2-ctl --list-devices

You will see something like this : 
    /dev/video0
    /dev/video1

Now,replace that number in the script: 
    dev = Device.from_id(n)

   
   
For calibration: 
 point camera towards checkerboard
 and run : 
    python3 calibrate.py

press : space to save the matrices

then run : python3 camera-live.py




cd ~/Desktop/multispec/.../camera/multispectral

# 1. Geometric calibration first (easiest to test)
python calibrate_geometric.py --mode manual --target noir
python calibrate_geometric.py --mode manual --target thermal

# 2. Radiometric calibration (optional but improves quality)
python calibrate_radiometric.py --step dark
python calibrate_radiometric.py --step flat

# 3. Temperature calibration (needs hot/cold references)
python calibrate_temperature.py

# 4. Run the full live system
python camera_live.py
