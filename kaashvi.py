import math
import os
import sys
import cv2
import numpy as np

IMAGE_PATH = "kaashvi_1.jpg"
MP4_OUT = "kaashvi_ascii_zoom.mp4"
PNG_OUT = "kaashvi_ascii_zoom.png"

RAMP = "$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. "
COLS = 155
FPS = 30
USE_COLOR = True
RECORD_SECONDS = 16.0


def build_ascii_canvas(img_bgr, cols=COLS):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Enhance contrast and subtle edge definition so eyes, hair, and face stay crisp
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    edges = cv2.Canny(enhanced, 65, 155)
    art_gray = np.clip(
        enhanced.astype(np.float32) - edges.astype(np.float32) * 0.25, 0, 255
    ).astype(np.uint8)

    h, w = gray.shape
    rows = max(1, int((h / w) * cols * 0.56))

    resized_gray = cv2.resize(art_gray, (cols, rows), interpolation=cv2.INTER_AREA)
    resized_bgr = cv2.resize(img_bgr, (cols, rows), interpolation=cv2.INTER_AREA)

    font = cv2.FONT_HERSHEY_PLAIN
    scale = 0.88
    thickness = 1
    (cw, ch), _ = cv2.getTextSize("W", font, scale, thickness)
    cell_w = max(5, cw + 1)
    cell_h = max(8, ch + 4)

    canvas_w = cols * cell_w + 48
    canvas_h = rows * cell_h + 48
    full_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    ramp_len = len(RAMP) - 1
    idx = np.clip(
        ((255 - resized_gray.astype(np.float32)) / 255.0) * ramp_len, 0, ramp_len
    ).astype(np.int32)

    row_y = []
    for r in range(rows):
        y = 28 + r * cell_h
        row_y.append(y)
        for c in range(cols):
            ch_txt = RAMP[idx[r, c]]
            if ch_txt == " ":
                continue
            if USE_COLOR:
                b, g, red = [int(v) for v in resized_bgr[r, c]]
                color = (
                    min(255, int(b * 1.2 + 22)),
                    min(255, int(g * 1.2 + 22)),
                    min(255, int(red * 1.2 + 22)),
                )
            else:
                color = (235, 235, 235)
            x = 24 + c * cell_w
            cv2.putText(full_canvas, ch_txt, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    return full_canvas, row_y


def crop_zoom_frame(canvas, zoom, focus_x, focus_y, out_w, out_h):
    out_w = max(1, int(out_w))
    out_h = max(1, int(out_h))
    ch, cw = canvas.shape[:2]

    cover_scale = max(out_w / cw, out_h / ch)
    fit_scale = min(out_w / cw, out_h / ch)
    base_scale = fit_scale + (cover_scale - fit_scale) * min(1.0, (zoom - 1.0) * 1.4 + 0.35)
    eff_scale = max(1e-6, base_scale * zoom)

    view_w = min(float(cw), out_w / eff_scale)
    view_h = min(float(ch), out_h / eff_scale)

    cx = cw * focus_x
    cy = ch * focus_y

    x1 = max(0.0, min(cw - view_w, cx - view_w / 2.0))
    y1 = max(0.0, min(ch - view_h, cy - view_h / 2.0))
    x2 = max(x1 + 1.0, min(float(cw), x1 + view_w))
    y2 = max(y1 + 1.0, min(float(ch), y1 + view_h))

    crop = canvas[int(y1) : int(y2), int(x1) : int(x2)]
    if crop.size == 0:
        crop = canvas

    interp = cv2.INTER_LINEAR if zoom > 1.1 else cv2.INTER_AREA
    resized = cv2.resize(crop, (out_w, out_h), interpolation=interp)

    frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    rh, rw = resized.shape[:2]
    ox = max(0, (out_w - rw) // 2)
    oy = max(0, (out_h - rh) // 2)
    frame[oy : oy + min(out_h, rh), ox : ox + min(out_w, rw)] = resized[: min(out_h, rh), : min(out_w, rw)]
    return frame


def main():
    if not os.path.exists(IMAGE_PATH):
        print(f"Missing {IMAGE_PATH} in current folder.")
        sys.exit(1)

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print(f"Unable to read {IMAGE_PATH}.")
        sys.exit(1)

    full_canvas, row_y = build_ascii_canvas(img, cols=COLS)
    ch, cw = full_canvas.shape[:2]
    total_rows = len(row_y)

    win_name = "Kaashvi ASCII Portrait"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    win_w, win_h = 640, 820
    cv2.resizeWindow(win_name, win_w, win_h)
    cv2.moveWindow(win_name, 380, 60)

    fullscreen = False
    reveal_rows = 0
    tick = 0
    paused = False
    writer = None
    record_frames_left = 0

    while True:
        if not paused:
            tick += 1
            if reveal_rows < total_rows:
                reveal_rows = min(total_rows, reveal_rows + 3)

        partial = full_canvas.copy()
        if reveal_rows < total_rows:
            cut_y = row_y[reveal_rows]
            partial[cut_y:, :] = 0
            # Soft glowing scanline where ASCII characters are currently drawing
            glow = partial.copy()
            cv2.line(glow, (0, cut_y), (cw, cut_y), (140, 255, 225), 5)
            partial = cv2.addWeighted(partial, 0.72, glow, 0.28, 0.0)

        # Continuous zoom-in / zoom-out motion so characters and full portrait both shine
        progress = reveal_rows / max(1, total_rows)
        if progress > 0.15:
            phase = (tick % 240) / 240.0
            wave = 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)
            zoom = 1.0 + wave * 2.35
            focus_x = 0.50 + 0.04 * math.sin(2.0 * math.pi * phase)
            focus_y = 0.37 - 0.06 * wave
        else:
            zoom = 1.0
            focus_x, focus_y = 0.5, 0.45

        try:
            _, _, rw, rh = cv2.getWindowImageRect(win_name)
            if rw > 120 and rh > 120:
                win_w, win_h = int(rw), int(rh)
        except Exception:
            pass

        frame = crop_zoom_frame(partial, zoom, focus_x, focus_y, win_w, win_h)
        cv2.imshow(win_name, frame)

        if writer is not None:
            out_frame = cv2.resize(frame, (540, 960), interpolation=cv2.INTER_AREA).astype(np.uint8)
            writer.write(out_frame)
            record_frames_left -= 1
            if record_frames_left <= 0:
                writer.release()
                writer = None
                print(f"Saved {MP4_OUT}")

        key = cv2.waitKey(max(1, int(1000 / FPS))) & 0xFF
        if key == 27:
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("f"), ord("F")):
            fullscreen = not fullscreen
            prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, prop)
        elif key in (ord("r"), ord("R")):
            reveal_rows = 0
            tick = 0
            paused = False
        elif key in (ord("s"), ord("S")):
            cv2.imwrite(PNG_OUT, frame)
            print(f"Saved {PNG_OUT}")
        elif key in (ord("m"), ord("M")) and writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(MP4_OUT, fourcc, FPS, (540, 960))
            reveal_rows = 0
            tick = 0
            paused = False
            record_frames_left = int(FPS * RECORD_SECONDS)
            print(f"Recording {MP4_OUT}...")

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()