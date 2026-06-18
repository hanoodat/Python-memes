import cv2
import mediapipe as mp
import os
import urllib.request
import numpy as np


# تحميل الموديلات

HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_detector.tflite"

if not os.path.exists(HAND_MODEL):
    print("Downloading hand model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        HAND_MODEL
    )

if not os.path.exists(FACE_MODEL):
    print("Downloading face model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        FACE_MODEL
    )

print("Models ready ✅")


BaseOptions           = mp.tasks.BaseOptions
HandLandmarker        = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
FaceDetector          = mp.tasks.vision.FaceDetector
FaceDetectorOptions   = mp.tasks.vision.FaceDetectorOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

hand_detector = HandLandmarker.create_from_options(
    HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.5,
    )
)

face_detector = FaceDetector.create_from_options(
    FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=FACE_MODEL),
        min_detection_confidence=0.6,
    )
)

# تحميل الصور

IMAGES = {
    "girl":     "girl.jpg",
    "bite":     "laugh.jpg",
    "shocked":  "shocked_cat.jpg",
    "thumbsup": "Thumps_up.jpg",
}

loaded_images = {}
for key, path in IMAGES.items():
    if os.path.exists(path):
        img = cv2.imread(path)
        if img is not None:
            loaded_images[key] = cv2.resize(img, (280, 280))
            print(f"OK: {path}")
        else:
            print(f"ERROR: {path}")
    else:
        print(f"NOT FOUND: {path}")

LABELS = {
    "girl":     "Girl",
    "bite":     "Bite",
    "shocked":  "Shocked",
    "thumbsup": "Thumbs Up",
}



def finger_states(lm):
    thumb  = lm[4].y < lm[2].y
    index  = lm[8].y  < lm[6].y
    middle = lm[12].y < lm[10].y
    ring   = lm[16].y < lm[14].y
    pinky  = lm[20].y < lm[18].y
    return thumb, index, middle, ring, pinky

def draw_hand(frame, lm, w, h):
    conns = [
        (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
        (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
        (15,16),(13,17),(17,18),(18,19),(19,20),(0,17)
    ]
    pts = [(int(l.x * w), int(l.y * h)) for l in lm]
    for a, b in conns:
        cv2.line(frame, pts[a], pts[b], (50, 220, 50), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1)

def get_face_box(face_result, w, h):
    if not face_result.detections:
        return None
    det  = face_result.detections[0]
    bbox = det.bounding_box
    return (int(bbox.origin_x), int(bbox.origin_y),
            int(bbox.width),    int(bbox.height))


# الإيماءات


def detect_gesture(all_lm, face_box, w, h):
    if not all_lm:
        return None

    # ── 1. THUMBS UP 
    for lm in all_lm:
        thumb_tip  = lm[4].y
        thumb_base = lm[2].y
        index_tip  = lm[8].y
        middle_tip = lm[12].y
        # الإبهام رافع + أعلى من السبابة والوسطى
        if thumb_tip < thumb_base - 0.04 and thumb_tip < index_tip and thumb_tip < middle_tip:
            return "thumbsup"

    # ── 2. BITE — سبابة قريبة من الفم 
    if len(all_lm) == 1:
        lm = all_lm[0]
        t, i, m, r, p = finger_states(lm)
        only_index = i and not m and not r and not p
        tip_x = int(lm[8].x * w)
        tip_y = int(lm[8].y * h)
        centered = w*0.2 < tip_x < w*0.8 and h*0.35 < tip_y < h*0.85
        if only_index and centered:
            return "bite"

    # ── 3. SHOCKED — إيدين مفتوحتين 
    if len(all_lm) == 2:
        _, i1, m1, r1, p1 = finger_states(all_lm[0])
        _, i2, m2, r2, p2 = finger_states(all_lm[1])
        if i1 and m1 and r1 and p1 and i2 and m2 and r2 and p2:
            return "shocked"

    # ── 4. GIRL — يد جنب الوجه 
    for lm in all_lm:
        mx = int(lm[9].x * w)
        my = int(lm[9].y * h)
        t, i, m, r, p = finger_states(lm)
        not_all_open = not (i and m and r and p)

        if face_box is not None:
            fx, fy, fw, fh = face_box
            on_side    = mx < fx + int(fw * 0.35) or mx > fx + fw - int(fw * 0.35)
            face_level = fy - int(fh*0.3) < my < fy + int(fh*0.9)
            near       = on_side and face_level
        else:
            near = (mx < w*0.3 or mx > w*0.7) and my < h*0.65

        if near and not_all_open:
            return "girl"

    return None


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: cannot open camera")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    current_gesture = None
    counter         = 0
    hold_counter    = 0
    confirmed       = None
    CONFIRM         = 6
    HOLD_FRAMES     = 50

    print("Camera ready — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # كشف الوجه
        face_result = face_detector.detect(mp_img)
        face_box    = get_face_box(face_result, w, h)
        if face_box:
            fx, fy, fw, fh = face_box
            cv2.rectangle(frame, (fx, fy), (fx+fw, fy+fh), (255, 180, 0), 1)

        # كشف اليدين
        hand_result = hand_detector.detect(mp_img)
        all_lm = []
        if hand_result.hand_landmarks:
            for hand in hand_result.hand_landmarks:
                all_lm.append(hand)
                draw_hand(frame, hand, w, h)

        # الإيماءة
        detected = detect_gesture(all_lm, face_box, w, h)

        if detected == current_gesture and detected is not None:
            counter += 1
        else:
            counter         = 0
            current_gesture = detected

        if counter >= CONFIRM:
            confirmed    = current_gesture
            hold_counter = HOLD_FRAMES
        elif hold_counter > 0:
            hold_counter -= 1
        else:
            confirmed = None

        # عرض الصورة
        if confirmed and confirmed in loaded_images:
            img = loaded_images[confirmed]
            frame[10:290, w-290:w-10] = img
            label = LABELS[confirmed]
            cv2.putText(frame, label, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 4)
            cv2.putText(frame, label, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,100), 2)
        else:
            cv2.putText(frame, "Show a gesture!", (12, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

        info = f"Hands:{len(all_lm)}  Face:{'yes' if face_box else 'no'}  [{current_gesture or 'none'}]"
        cv2.putText(frame, info, (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130,130,130), 1)

        cv2.imshow("Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hand_detector.close()
    face_detector.close()
    print("Bye!")

if __name__ == "__main__":
    main()
