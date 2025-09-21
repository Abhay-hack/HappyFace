import cv2
import time
import os
import numpy as np
from deepface import DeepFace

# -----------------------------
# Load Haar Cascades
# -----------------------------
HAARCASCADE_PATH = cv2.data.haarcascades
face_cascade = cv2.CascadeClassifier(os.path.join(HAARCASCADE_PATH, "haarcascade_frontalface_default.xml"))
eye_cascade = cv2.CascadeClassifier(os.path.join(HAARCASCADE_PATH, "haarcascade_eye.xml"))
smile_cascade = cv2.CascadeClassifier(os.path.join(HAARCASCADE_PATH, "haarcascade_smile.xml"))

# -----------------------------
# Load Emojis
# -----------------------------
EMOTIONS = ["angry", "fear", "happy", "sad", "surprise", "neutral"]
emoji_dict = {}
for emotion in EMOTIONS:
    emoji_path = f"{emotion}.png"
    if os.path.exists(emoji_path):
        emoji_dict[emotion] = cv2.imread(emoji_path, cv2.IMREAD_UNCHANGED)

def overlay_image(background, overlay, x, y, w, h):
    """Overlay transparent PNG image"""
    try:
        overlay_resized = cv2.resize(overlay, (w, h))
        alpha_mask = overlay_resized[:, :, 3] / 255.0
        for c in range(3):
            background[y:y+h, x:x+w, c] = alpha_mask * overlay_resized[:, :, c] + \
                                          (1 - alpha_mask) * background[y:y+h, x:x+w, c]
    except Exception:
        pass
    return background

# -----------------------------
# Image effect functions
# -----------------------------
def apply_sepia(frame):
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    return cv2.transform(frame, kernel)

def apply_negative(frame):
    return cv2.bitwise_not(frame)

# -----------------------------
# Webcam setup
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

is_gray = False
is_sepia = False
is_negative = False
prev_time = time.time()
fps = 0
snapshot_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Mirror effect
    display_frame = frame.copy()

    # Apply image effects
    if is_gray:
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)
    if is_sepia:
        display_frame = apply_sepia(display_frame)
    if is_negative:
        display_frame = apply_negative(display_frame)

    gray_for_detection = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # -----------------------------
    # Detect faces
    # -----------------------------
    faces = face_cascade.detectMultiScale(gray_for_detection, scaleFactor=1.1, minNeighbors=5)
    cv2.putText(display_frame, f'Faces: {len(faces)}', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    for (x, y, w, h) in faces:
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        roi_frame = frame[y:y+h, x:x+w]
        roi_display = display_frame[y:y+h, x:x+w]

        # -----------------------------
        # Emotion recognition
        # -----------------------------
        try:
            result = DeepFace.analyze(roi_frame, actions=['emotion'], enforce_detection=False)
            emotion_label = result[0]['dominant_emotion']

            # Draw text above face
            cv2.putText(display_frame, emotion_label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

            # Overlay emoji below text
            if emotion_label.lower() in emoji_dict:
                emoji_img = emoji_dict[emotion_label.lower()]
                emoji_width = int(w * 0.25)
                emoji_height = int(emoji_img.shape[0] * (emoji_width / emoji_img.shape[1]))

                # Center emoji horizontally, place below text
                x_offset = x + int((w - emoji_width) / 2)
                y_offset = y - 10 + 25  # below text
                if y_offset + emoji_height > display_frame.shape[0]:
                    y_offset = display_frame.shape[0] - emoji_height
                overlay_image(display_frame, emoji_img, x_offset, y_offset, emoji_width, emoji_height)
        except Exception as e:
            print("⚠️ Emotion detection failed:", e)

        # Detect eyes
        eyes = eye_cascade.detectMultiScale(gray_for_detection[y:y+h, x:x+w],
                                            scaleFactor=1.1, minNeighbors=10)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_display, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 2)

        # Detect smiles
        smiles = smile_cascade.detectMultiScale(gray_for_detection[y:y+h, x:x+w],
                                                scaleFactor=1.7, minNeighbors=15, minSize=(25, 25))
        for (sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_display, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)

    # -----------------------------
    # FPS calculation
    # -----------------------------
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time
    cv2.putText(display_frame, f'FPS: {int(fps)}', (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Instructions
    cv2.putText(display_frame, "Press 'g' Gray, 'c' Color, 'n' Negative, 'e' Sepia, 's' Snapshot, 'q' Quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Emotion Detection", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('g'):
        is_gray = True
        is_sepia = False
        is_negative = False
    elif key == ord('c'):
        is_gray = False
        is_sepia = False
        is_negative = False
    elif key == ord('n'):
        is_negative = True
        is_gray = False
        is_sepia = False
    elif key == ord('e'):
        is_sepia = True
        is_gray = False
        is_negative = False
    elif key == ord('s'):
        snapshot_count += 1
        cv2.imwrite(f'snapshot_{snapshot_count}.png', frame)
        print(f"📸 Snapshot saved: snapshot_{snapshot_count}.png")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
