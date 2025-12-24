# hand_desktop_control_final.py
# Final "Simple & Reliable" gesture controller (Move / Click / Drag / Fist / Scroll)
# Run: py -3.11 hand_desktop_control_final.py

import time, math
from collections import deque
import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# ---------------- CONFIG ----------------
CAM_INDEX = 0                       # usually Camo; change if yours differs
CAM_WIDTH = 640
CAM_HEIGHT = 360
CAM_FPS = 30

# Smoothing (light Kalman)
PROCESS_NOISE = 1e-3
MEASUREMENT_NOISE = 1e-2
DEAD_ZONE = 0.004                   # ignore tiny jitter (normalized)
MAX_FRAME_DELTA = 0.20              # clamp huge jumps (normalized)
SMOOTH_MOVE_DURATION = 0.0

# Gesture thresholds (tuned conservative for "tips pinch", tilted hand, Dell)
PINCH_THRESHOLD = 0.18              # tips touching (smaller = must be closer)
PINCH_RELEASE_THRESHOLD = 0.26      # hysteresis on release
PINCH_CLICK_MAX = 0.20              # quick pinch <= this -> click
PINCH_DRAG_HOLD = 0.38              # hold pinch >= this -> start drag

# Middle finger must be folded/close to palm to allow click (prevents scroll conflict)
MIDDLE_CLOSED_MAX = 1.05            # normalized distance (lower = folded)

# Fist threshold (right click)
FIST_THRESHOLD = 0.55               # avg fingertip->wrist smaller -> fist

# Two-finger scroll detection (relaxed but requires y-alignment)
TWOFINGER_EXT_MIN = 1.15
TWOFINGER_SPREAD_MAX = 0.06
TWOFINGER_YALIGN_MAX = 0.07

# Swipe disabled in final mode
SWIPE_HISTORY = 8
SWIPE_COOLDOWN = 0.9

SCROLL_SENSITIVITY = 9

CONFIRM_FRAMES = 4                  # require N-frame confirmation

# Window placement: move OpenCV preview to top-right so clicks won't interact with it accidentally
WINDOW_POS_X = None  # computed at runtime
WINDOW_POS_Y = 10

# UI
WINDOW_NAME = "Hand Control (final) - g toggle, q quit"
pyautogui.FAILSAFE = False

# -------------- Utilities / Kalman --------------
class Kalman1D:
    def __init__(self, q=PROCESS_NOISE, r=MEASUREMENT_NOISE):
        self.x = 0.5
        self.P = 1.0
        self.Q = q
        self.R = r
    def update(self, z):
        x_pred = self.x
        P_pred = self.P + self.Q
        K = P_pred / (P_pred + self.R)
        self.x = x_pred + K * (z - x_pred)
        self.P = (1 - K) * P_pred
        return self.x

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def hand_ref_size(landmarks):
    return math.hypot(landmarks[9].x - landmarks[0].x, landmarks[9].y - landmarks[0].y) + 1e-6

def avg_tip_dist_to_wrist(landmarks):
    tips = [8, 12, 16, 20]
    s = 0.0
    for t in tips:
        s += math.hypot(landmarks[t].x - landmarks[0].x, landmarks[t].y - landmarks[0].y)
    return s / len(tips)

def normalized_to_screen(xn, yn, w, h):
    sx = w * (1.0 - xn)
    sy = h * yn
    return int(sx), int(sy)

# -------------- Gesture State --------------
class State:
    IDLE = "IDLE"
    PINCHING = "PINCHING"
    DRAGGING = "DRAGGING"
    SCROLLING = "SCROLLING"
    FIST = "FIST"

# -------------- Main --------------
def main():
    screen_w, screen_h = pyautogui.size()
    global WINDOW_POS_X
    WINDOW_POS_X = max(10, screen_w - CAM_WIDTH - 10)

    # open camera
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)

    # check camera
    if not cap.isOpened():
        print("Camera index", CAM_INDEX, "failed to open. Change CAM_INDEX if needed.")
        return

    # Kalman filters
    kf_x = Kalman1D()
    kf_y = Kalman1D()

    hands = mp_hands.Hands(max_num_hands=1, model_complexity=1, min_detection_confidence=0.6, min_tracking_confidence=0.55)

    gesture_enabled = False
    prev_norm = np.array([0.5, 0.5])
    last_time = time.time()

    pinch_hist = deque(maxlen=CONFIRM_FRAMES)
    twofinger_hist = deque(maxlen=CONFIRM_FRAMES)
    fist_hist = deque(maxlen=CONFIRM_FRAMES)

    swipe_buf = deque(maxlen=SWIPE_HISTORY)

    state = State.IDLE
    pinch_active = False
    pinch_start = None
    dragging = False
    last_swipe = 0
    last_action = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.moveWindow(WINDOW_NAME, WINDOW_POS_X, WINDOW_POS_Y)

    print("Starting final hand control. Press 'g' to toggle gestures, 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # show black frame if none
                black = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
                cv2.imshow(WINDOW_NAME, black)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            now = time.time()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            found = False
            if results.multi_hand_landmarks and gesture_enabled:
                lm = results.multi_hand_landmarks[0].landmark
                found = True

                idx = lm[8]
                thumb = lm[4]
                middle = lm[12]
                ring = lm[16]

                cur = np.array([idx.x, idx.y])

                # smoothing
                sx = kf_x.update(cur[0])
                sy = kf_y.update(cur[1])
                smooth = np.array([sx, sy])

                # dead zone / clamp
                if np.linalg.norm(smooth - prev_norm) < DEAD_ZONE:
                    swipe_buf.append((smooth[0], now))
                else:
                    if abs(smooth[0] - prev_norm[0]) > MAX_FRAME_DELTA or abs(smooth[1] - prev_norm[1]) > MAX_FRAME_DELTA:
                        swipe_buf.append((smooth[0], now))
                    else:
                        px, py = normalized_to_screen(smooth[0], smooth[1], screen_w, screen_h)
                        try:
                            pyautogui.moveTo(px, py, duration=SMOOTH_MOVE_DURATION)
                        except Exception:
                            pass
                        prev_norm = smooth
                        swipe_buf.append((smooth[0], now))

                ref = hand_ref_size(lm)
                avg_tip = avg_tip_dist_to_wrist(lm)
                normalized_open = avg_tip / ref

                pinch_dist = math.hypot(idx.x - thumb.x, idx.y - thumb.y)
                pinch_norm = pinch_dist / ref

                idx_ext = math.hypot(idx.x - lm[0].x, idx.y - lm[0].y) / ref
                mid_ext = math.hypot(middle.x - lm[0].x, middle.y - lm[0].y) / ref
                ring_ext = math.hypot(ring.x - lm[0].x, ring.y - lm[0].y) / ref

                twofinger_pair = (idx_ext > TWOFINGER_EXT_MIN and mid_ext > TWOFINGER_EXT_MIN and
                                  abs(idx.x - middle.x) < TWOFINGER_SPREAD_MAX and
                                  abs(idx.y - middle.y) < TWOFINGER_YALIGN_MAX)

                is_fist = (normalized_open < FIST_THRESHOLD)

                # confirmations
                pinch_hist.append(pinch_norm < PINCH_THRESHOLD)
                twofinger_hist.append(twofinger_pair)
                fist_hist.append(is_fist)

                pinch_conf = sum(pinch_hist) >= (len(pinch_hist) // 2 + 1)
                two_conf = sum(twofinger_hist) >= (len(twofinger_hist) // 2 + 1)
                fist_conf = sum(fist_hist) >= (len(fist_hist) // 2 + 1)

                # Gesture finite-state machine (strict priorities)
                if state == State.IDLE:
                    # fist (right click) highest priority — very reliable
                    if fist_conf:
                        # debounce fist by time
                        if now - (last_time or 0) > 0.4:
                            try:
                                pyautogui.click(button='right')
                                last_action = "right click (fist)"
                            except Exception:
                                pass
                            last_time = now
                    # pinch (click/drag)
                    elif pinch_conf:
                        # require middle finger folded to avoid accidental clicks during 2-finger shape
                        # middle folded => mid_ext small
                        if mid_ext < MIDDLE_CLOSED_MAX:
                            state = State.PINCHING
                            pinch_active = True
                            pinch_start = now
                            last_action = "pinch start"
                    # two-finger scroll
                    elif two_conf:
                        state = State.SCROLLING
                        last_action = "scroll start"
                    # else remain idle
                elif state == State.PINCHING:
                    # continue while pinch holds (with hysteresis)
                    # treat as pinch if still below release threshold
                    # use PINCH_RELEASE_THRESHOLD to avoid flicker
                    currently_pinched = (pinch_norm < PINCH_RELEASE_THRESHOLD)
                    if currently_pinched:
                        # determine drag start after hold
                        hold = now - (pinch_start or now)
                        if hold >= PINCH_DRAG_HOLD and not dragging:
                            # start drag only if middle+ring fingers are folded (stable pinch)
                            if mid_ext < MIDDLE_CLOSED_MAX and ring_ext < MIDDLE_CLOSED_MAX:
                                try:
                                    pyautogui.mouseDown()
                                    dragging = True
                                    state = State.DRAGGING
                                    last_action = "drag start"
                                except Exception:
                                    pass
                    else:
                        # pinch released -> quick click if short pinch
                        pinch_duration = now - (pinch_start or now)
                        if pinch_duration <= PINCH_CLICK_MAX and mid_ext < MIDDLE_CLOSED_MAX:
                            try:
                                pyautogui.click()
                                last_action = f"click ({pinch_duration:.2f}s)"
                            except Exception:
                                pass
                        # reset
                        state = State.IDLE
                        pinch_active = False
                        pinch_start = None
                elif state == State.DRAGGING:
                    # continue dragging while pinch holds (use pinch_norm hysteresis)
                    if not (pinch_norm < PINCH_RELEASE_THRESHOLD):
                        # release drag
                        if dragging:
                            try:
                                pyautogui.mouseUp()
                                last_action = "drag end"
                            except Exception:
                                pass
                        dragging = False
                        state = State.IDLE
                elif state == State.SCROLLING:
                    # scroll while two-finger remains confirmed
                    if two_conf:
                        # compute vertical motion using prev_norm and smooth
                        vy = (prev_norm[1] - smooth[1]) / max(1e-6, now - (last_time or now))
                        scroll_amt = int(vy * SCROLL_SENSITIVITY * 10)
                        if abs(scroll_amt) >= 1:
                            try:
                                pyautogui.scroll(scroll_amt)
                                last_action = f"scroll {scroll_amt}"
                            except Exception:
                                pass
                    else:
                        state = State.IDLE
                        last_action = "scroll end"

                # draw feedback
                mp_drawing.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

            else:
                # no hand or gestures disabled
                # slowly nudge kalman towards center
                kf_x.update(0.5)
                kf_y.update(0.5)
                swipe_buf.clear()
                pinch_hist.clear()
                twofinger_hist.clear()
                fist_hist.clear()
                if dragging:
                    try:
                        pyautogui.mouseUp()
                    except Exception:
                        pass
                    dragging = False
                    state = State.IDLE
                    last_action = "drag cancelled (hand lost)"

            # HUD + instructions
            status = f"Gestures: {'ON' if gesture_enabled else 'OFF'} | State: {state} | Last: {last_action or '-'}"
            cv2.putText(frame, status, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 220, 50), 2)
            cv2.putText(frame, "Toggle: g | Quit: q", (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('g'):
                gesture_enabled = not gesture_enabled
                print("Gesture control:", "ENABLED" if gesture_enabled else "DISABLED")
                # reset
                state = State.IDLE
                pinch_hist.clear(); twofinger_hist.clear(); fist_hist.clear(); swipe_buf.clear()
                pinch_active = False; pinch_start = None; dragging = False
            if key == ord('q'):
                break

            last_time = now

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
