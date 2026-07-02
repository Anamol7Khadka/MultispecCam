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



