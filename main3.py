# main_two_model_json_realtime.py
"""
Two-model YOLO realtime detector with JSON descriptions, TTS, dedupe and persistence.

How to use:
- Put your JSON descriptions file (e.g. "coco_descriptions.json") in the same folder or set DESCRIPTIONS_JSON path.
- Ensure your custom model path is correct (CUSTOM_MODEL_PATH).
- Ensure `yolov8n.pt` is reachable (COCO_MODEL_PATH) or change to your preferred base model.
- Run: python main_two_model_json_realtime.py
- Press 'q' in the window to quit.

This script assumes Windows for TTS via SAPI5 (pywin32 / win32com.client).
"""

import os
import time
import json
import queue
import multiprocessing as mp
from multiprocessing import Manager
from dotenv import load_dotenv

import cv2
from ultralytics import YOLO

# Windows TTS
try:
    import win32com.client as wincl
except Exception:
    wincl = None

# ---------------- CONFIG (edit only these if needed) ----------------
load_dotenv()  # harmless; not required for JSON approach

# Models (set to your files)
CUSTOM_MODEL_PATH = r"C:\Users\user\runs\detect\train_full\weights\best_fixed.pt"  # your custom model
COCO_MODEL_PATH   = r"yolov8n.pt"  # base coco model (or full path)

# Descriptions JSON (map class name -> string or dict {use, purpose})
DESCRIPTIONS_JSON = r"coco_descriptions.json"

# Detection/display settings
CONFIDENCE_DRAW_THRESHOLD = 0.35  # show boxes if conf >= this
SPEAK_CONF_THRESHOLD = 0.75     # only speak if conf >= this
SPEAK_COOLDOWN = 8.0             # seconds before repeating talk for same instance
PERSIST_MIN_FRAMES = 4          # require this many consecutive frames before announcing
PERSIST_DECAY = 1                # frames to decrement when not seen (simple decay)
IOU_DEDUPE_THRESH = 0.50        # IoU threshold to consider overlap same object

# Popup / visual settings
SHOW_POPUP_MAX_CHARS = 80
POPUP_HEIGHT = 52
POPUP_PADDING = 6
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
POPUP_BG = (0, 0, 0)
POPUP_TEXT = (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
THICKNESS = 2

# Optional: whitelist of classes to allow (None means allow all)
# Example: {"smartwatch", "pen"}  or None
CLASS_WHITELIST = None

# --------------------------------------------------------------------

def safe_load_json(path):
    """Load descriptions JSON and normalize entries to strings."""
    if not os.path.exists(path):
        print(f"[WARN] Descriptions file not found: {path}")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        clean = {}
        for k, v in data.items():
            if isinstance(v, dict):
                use = v.get("use", "").strip()
                purpose = v.get("purpose", "").strip()
                if use and purpose:
                    txt = f"{use}. {purpose}"
                elif purpose:
                    txt = purpose
                elif use:
                    txt = use
                else:
                    txt = "Description unavailable."
                clean[k] = txt
            else:
                clean[k] = str(v)
        return clean
    except Exception as e:
        print("Error loading descriptions JSON:", e)
        return {}

# ------------------ IoU and dedupe helpers ------------------
def iou(boxA, boxB):
    """Compute IoU between two boxes (x1,y1,x2,y2)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    areaA = max(1, (boxA[2] - boxA[0])) * max(1, (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0])) * max(1, (boxB[3] - boxB[1]))
    union = areaA + areaB - interArea
    return interArea / union if union > 0 else 0.0

def dedupe_overlaps(detections, iou_thresh=0.5):
    """
    detections: list of (x1,y1,x2,y2,conf,name,model_tag)
    Keep highest-conf detection per overlapping group (IoU > iou_thresh).
    """
    if not detections:
        return []
    dets = sorted(detections, key=lambda x: x[4], reverse=True)
    keep = []
    removed = [False] * len(dets)
    for i, di in enumerate(dets):
        if removed[i]:
            continue
        keep.append(di)
        for j in range(i + 1, len(dets)):
            if removed[j]:
                continue
            dj = dets[j]
            if iou((di[0], di[1], di[2], di[3]), (dj[0], dj[1], dj[2], dj[3])) > iou_thresh:
                removed[j] = True
    return keep

# ---------------- TTS worker (Windows SAPI5) ----------------
def tts_worker(q: mp.Queue, stop_event: mp.Event):
    """Speak object names from queue using SAPI5 (worker process)."""
    if wincl is None:
        print("[WARN] win32com.client not found: TTS disabled. Install pywin32 if you want speech.")
        return
    try:
        speaker = wincl.Dispatch("SAPI.SpVoice")
    except Exception as e:
        print("[WARN] Could not initialize SAPI5 speaker:", e)
        return

    while not stop_event.is_set():
        try:
            name = q.get(timeout=0.5)
        except queue.Empty:
            continue
        except Exception:
            continue
        if name is None:
            continue
        try:
            speaker.Speak(f"{name}", 0x01)  # blocking speak in worker
        except Exception as e:
            print("TTS speak error:", e)

# --------------- small drawing helper ----------------
def draw_popup(frame, x, y, width, lines):
    """Draw popup rectangle and up to two lines of text."""
    h = POPUP_HEIGHT
    x2 = min(x + width, frame.shape[1] - 4)
    y2 = min(y + h, frame.shape[0] - 4)
    cv2.rectangle(frame, (x, y), (x2, y2), POPUP_BG, -1)
    ty = y + 16
    for i, ln in enumerate(lines[:2]):
        txt = ln[:SHOW_POPUP_MAX_CHARS]
        cv2.putText(frame, txt, (x + POPUP_PADDING, ty), FONT, 0.45, POPUP_TEXT, 1)
        ty += 18

# --------------------- Main ---------------------
def main():
    print("Starting two-model realtime detector (JSON descriptions, dedupe + persistence).")

    # Load descriptions
    descriptions = safe_load_json(DESCRIPTIONS_JSON)
    if not descriptions:
        print("[WARN] Descriptions JSON empty. Popups will show 'Description unavailable'.")

    manager = Manager()
    tts_queue = manager.Queue()
    stop_event = manager.Event()

    # start TTS worker (if win32 available)
    tts_proc = None
    if wincl is not None:
        tts_proc = mp.Process(target=tts_worker, args=(tts_queue, stop_event), daemon=True)
        tts_proc.start()
    else:
        print("[INFO] TTS worker not started (win32com missing).")

    # Load models
    try:
        print("Loading custom model from:", CUSTOM_MODEL_PATH)
        custom_model = YOLO(CUSTOM_MODEL_PATH)
    except Exception as e:
        print("Error loading custom model:", e)
        custom_model = None

    try:
        print("Loading COCO model from:", COCO_MODEL_PATH)
        coco_model = YOLO(COCO_MODEL_PATH)
    except Exception as e:
        print("Error loading COCO model:", e)
        coco_model = None

    if custom_model is None and coco_model is None:
        print("No model loaded. Exiting.")
        stop_event.set()
        if tts_proc and tts_proc.is_alive():
            tts_proc.terminate()
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam. Exiting.")
        stop_event.set()
        if tts_proc and tts_proc.is_alive():
            tts_proc.terminate()
        return

    last_spoken = {}      # instance_key -> last time spoken
    persist_counts = {}   # instance_key -> consecutive frames seen

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("No frame - exiting loop.")
                break

            all_detections = []  # (x1,y1,x2,y2,conf,name,tag)

            # Run both models and collect detections
            for model, tag in ((custom_model, "custom"), (coco_model, "coco")):
                if model is None:
                    continue
                try:
                    results = model(frame, conf=CONFIDENCE_DRAW_THRESHOLD, verbose=False)
                    if len(results) == 0:
                        continue
                    r = results[0]
                    boxes = getattr(r, "boxes", None)
                    if boxes is None:
                        continue
                    names_map = getattr(r, "names", {})
                    for b in boxes.data.tolist():
                        x1, y1, x2, y2, conf, cls_idx = b
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        conf = float(conf)
                        cls_idx = int(cls_idx)
                        name = names_map.get(cls_idx, f"cls{cls_idx}")
                        if CLASS_WHITELIST is not None and name not in CLASS_WHITELIST:
                            continue
                        all_detections.append((x1, y1, x2, y2, conf, name, tag))
                except Exception:
                    # ignore per-frame model failures to keep loop robust
                    continue

            # Deduplicate overlapping boxes (keep highest-confidence)
            all_detections = dedupe_overlaps(all_detections, iou_thresh=IOU_DEDUPE_THRESH)

            # Persistence tracking: build seen set for this frame
            seen_this_frame = set()
            # We use a coarse instance key using rounded center to distinguish nearby instances.
            for x1, y1, x2, y2, conf, name, tag in all_detections:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                inst_key = f"{name}_{(cx//40, cy//40)}"
                # increment persistence
                persist_counts[inst_key] = persist_counts.get(inst_key, 0) + 1
                seen_this_frame.add(inst_key)

            # decay counts not seen this frame
            for k in list(persist_counts.keys()):
                if k not in seen_this_frame:
                    persist_counts[k] -= PERSIST_DECAY
                    if persist_counts[k] <= 0:
                        del persist_counts[k]

            # Draw detections and handle TTS (only for persistent high-conf detections)
            object_counts = {}
            for x1, y1, x2, y2, conf, name, tag in all_detections:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                inst_key = f"{name}_{(cx//40, cy//40)}"

                # Draw bounding box and label
                label = f"{name} {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, THICKNESS)
                cv2.putText(frame, label, (x1, max(y1 - 8, 10)), FONT, FONT_SCALE, TEXT_COLOR, THICKNESS)

                # Popup description from JSON
                desc_text = descriptions.get(name)
                if desc_text is None:
                    desc_text = "Description unavailable."
                parts = [p.strip() for p in desc_text.replace("\n", " ").split(". ") if p.strip()]
                lines = []
                if len(parts) >= 1:
                    lines.append(parts[0] + ("" if parts[0].endswith(".") else "."))
                if len(parts) >= 2:
                    lines.append(parts[1] + ("" if parts[1].endswith(".") else "."))
                if not lines:
                    lines = [desc_text[:SHOW_POPUP_MAX_CHARS]]

                # Compute popup position below the box; if overflow then above
                popup_x = x1
                popup_y = y2 + 6
                if popup_y + POPUP_HEIGHT > frame.shape[0] - 4:
                    popup_y = max(y1 - POPUP_HEIGHT - 6, 4)
                max_len = max(len(lines[0]), len(lines[1]) if len(lines) > 1 else 0)
                approx_w = min(int(max_len * 7) + 20, frame.shape[1] - popup_x - 4)
                draw_popup(frame, popup_x, popup_y, approx_w, lines)

                # counts
                object_counts[name] = object_counts.get(name, 0) + 1

                # TTS condition:
                # - conf >= SPEAK_CONF_THRESHOLD
                # - instance seen for at least PERSIST_MIN_FRAMES consecutive frames
                # - cooldown passed for that instance
                if conf >= SPEAK_CONF_THRESHOLD and persist_counts.get(inst_key, 0) >= PERSIST_MIN_FRAMES:
                    now = time.time()
                    last = last_spoken.get(inst_key, 0)
                    if now - last > SPEAK_COOLDOWN:
                        # enqueue speech (name only)
                        try:
                            if wincl is not None:
                                tts_queue.put_nowait(name)
                            last_spoken[inst_key] = now
                        except Exception:
                            pass

            # draw counts in top-left
            y_off = 30
            for nm, cnt in object_counts.items():
                txt = f"{nm} x{cnt}"
                cv2.putText(frame, txt, (10, y_off), FONT, 0.55, (0, 255, 255), 2)
                y_off += 24

            cv2.imshow("Two-model YOLO - JSON descriptions", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        stop_event.set()
        if cap:
            cap.release()
        cv2.destroyAllWindows()
        if tts_proc and tts_proc.is_alive():
            tts_proc.terminate()
        print("Exiting cleanly.")

if __name__ == "__main__":
    main()
