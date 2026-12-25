# ascii-portrait-zoom

Animated ASCII portrait renderer in Python using OpenCV and NumPy with line-by-line scanline reveal, smooth zoom-in/zoom-out motion, centered resizable window controls, and MP4 export.

## Description
`kaashvi.py` converts a portrait image (`kaashvi_1.jpg`) into a high-resolution color or monochrome ASCII canvas with CLAHE contrast enhancement and subtle Canny edge emphasis. It reveals the artwork line by line with a glowing scanline, smoothly zooms in and out to showcase character detail, and lets you export a 16-second vertical reel clip (`kaashvi_ascii_zoom.mp4`) or still snapshot (`kaashvi_ascii_zoom.png`).

## Repository Link
https://github.com/Gracyclub/ascii-portrait-zoom

## Project Structure
- `kaashvi.py` — Main ASCII animation and export script
- `kaashvi_1.jpg` — Source portrait image (place in the same folder)
- `.gitignore` — Excludes local media exports and cache files

## Requirements
```bash
pip install opencv-python numpy
