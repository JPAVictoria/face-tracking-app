import cv2
import numpy as np
import time
from hands import HandTracker
from blink_detector import BlinkDetector

PALETTE = [
    ("Red",    (0,   0,   255)),
    ("Orange", (0,   140, 255)),
    ("Yellow", (0,   220, 220)),
    ("Green",  (0,   200, 80)),
    ("Blue",   (255, 80,  0)),
    ("Purple", (200, 0,   200)),
    ("White",  (255, 255, 255)),
]
BRUSH = 6
PALETTE_H = 70


def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y


def draw_palette(frame, current_color):
    h, w = frame.shape[:2]
    sw = w // len(PALETTE)
    for i, (name, color) in enumerate(PALETTE):
        x1, x2 = i * sw, (i + 1) * sw
        cv2.rectangle(frame, (x1, 0), (x2, PALETTE_H), color, -1)
        if color == current_color:
            cv2.rectangle(frame, (x1 + 3, 3), (x2 - 3, PALETTE_H - 3), (255, 255, 255), 3)
        cv2.putText(frame, name, (x1 + 6, PALETTE_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)


def color_at_x(x, w):
    sw = w // len(PALETTE)
    return PALETTE[min(x // sw, len(PALETTE) - 1)][1]


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera — check macOS permissions.")

    hand_tracker = HandTracker(num_hands=1)
    blinker = BlinkDetector()

    canvas = None
    current_color = PALETTE[0][1]
    prev_pt = None
    prev_time = time.time()
    flash_until = 0  # timestamp until which to show "Cleared!" flash

    print("Gestures: index finger up = draw | hover top bar = pick color")
    print("Blink 3x to clear the canvas. [q] to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- blink detection (runs every frame) ---
        if blinker.update(rgb):
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            flash_until = time.time() + 1.0

        # --- hand / drawing ---
        hands = hand_tracker.detect(rgb)
        mode = "IDLE"
        tip_pt = None

        if hands:
            lm = hands[0]
            ix = int(lm[8].x * w)
            iy = int(lm[8].y * h)
            tip_pt = (ix, iy)
            index_up = finger_up(lm, 8, 6)

            if iy < PALETTE_H and index_up:
                current_color = color_at_x(ix, w)
                mode = "PICK"
                prev_pt = None
            elif index_up:
                mode = "DRAW"
            else:
                prev_pt = None

        if mode == "DRAW" and tip_pt:
            if prev_pt:
                cv2.line(canvas, prev_pt, tip_pt, current_color, BRUSH)
            prev_pt = tip_pt
        elif mode != "PICK":
            prev_pt = None

        # --- compose output ---
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
        fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        output = cv2.add(bg, fg)

        draw_palette(output, current_color)

        if tip_pt:
            cv2.circle(output, tip_pt, BRUSH + 2, current_color, 2)

        # blink counter indicator (bottom left)
        blink_n = blinker.blink_count()
        for i in range(3):
            color = (0, 220, 255) if i < blink_n else (80, 80, 80)
            cv2.circle(output, (20 + i * 22, h - 20), 8, color, -1)

        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        if now < flash_until:
            cv2.putText(output, "CLEARED!", (w // 2 - 70, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 220, 255), 3)

        status = {"DRAW": "Drawing", "PICK": "Picking color", "IDLE": "Idle"}[mode]
        cv2.putText(output, f"{status}  FPS:{fps:.0f}",
                    (70, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        cv2.putText(output, "[q]quit",
                    (w - 90, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        cv2.imshow("Finger Draw", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    hand_tracker.close()
    blinker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
