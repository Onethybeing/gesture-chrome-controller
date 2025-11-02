import cv2
import mediapipe as mp
import time
import csv
import os

# --- Mappings: Key pressed -> Gesture Label ---
GESTURE_MAP = {
    '0': 'BACKGROUND',
    '1': 'INDEX_ONLY',
    '2': 'MIDDLE_ONLY',
    '3': 'PALM_OPEN',
    '4': 'THUMB_ONLY'
}

DATA_FILE = 'gestures.csv'

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# We'll initialize Hands inside the captue loop context (safer for debug)


def normalize_landmarks(hand_landmarks):
    relative_coords = []
    wrist = hand_landmarks.landmark[0]
    for lm in hand_landmarks.landmark:
        relative_coords.append(lm.x - wrist.x)
        relative_coords.append(lm.y - wrist.y)
        relative_coords.append(lm.z - wrist.z)
    max_val = max(map(abs, relative_coords))
    if max_val == 0:
        return [0.0] * 63
    normalized_coords = [coord / max_val for coord in relative_coords]
    return normalized_coords


def main():
    print('Starting collect_data_forced.py')
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    print('VideoCapture created. isOpened():', cap.isOpened())

    # Create file and write header if it doesn't exist
    file_exists = os.path.exists(DATA_FILE)
    with open(DATA_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ['label'] + [f'{axis}{i}' for i in range(21) for axis in ['x', 'y', 'z']]
            writer.writerow(header)

    print('--- Gesture Data Collector (FORCED WINDOW) ---')
    print("Show a gesture, then press the key to record.")
    for key, gesture in GESTURE_MAP.items():
        print(f"  Press '{key}' for: {gesture}")
    print("\nPress 'q' to quit.")

    last_key_press = ""
    last_save_time = 0

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    ) as hands:

        win_name = 'Data Collection FORCED'
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        try:
            cv2.moveWindow(win_name, 100, 100)
            print('Moved window to (100,100)')
        except Exception as e:
            print('moveWindow failed:', e)
        cv2.resizeWindow(win_name, 800, 600)

        start = time.time()
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print('Camera frame read failed; exiting loop.')
                break

            img = cv2.flip(frame, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            display_text = "Show a gesture and press a key"

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Print a lightweight heartbeat so we can confirm loop is running
            if int(time.time() - start) % 5 == 0:
                print(f'[t={int(time.time()-start)}s] Frame ok={success}, hand_detected={bool(results.multi_hand_landmarks)}')

            # Check key presses
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                try:
                    key_char = chr(key)
                except:
                    key_char = ''
                if key_char == 'q':
                    print('User requested quit via q')
                    break
                elif key_char in GESTURE_MAP and results.multi_hand_landmarks:
                    label = GESTURE_MAP[key_char]
                    features = normalize_landmarks(hand_landmarks)
                    with open(DATA_FILE, 'a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([label] + features)
                    print(f'Saved: {label} (key {key_char})')
                    last_key_press = f"Saved: {label}"
                    last_save_time = time.time()
                else:
                    if key_char in GESTURE_MAP:
                        print('Key pressed but no hand detected; not saved.')

            # Show status on screen
            if time.time() - last_save_time < 1.0:
                display_text = last_key_press

            cv2.putText(img, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(img, "Press 'q' to quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow(win_name, img)

    cap.release()
    cv2.destroyAllWindows()
    print(f'Done. Data saved to {DATA_FILE} (if any samples were recorded)')

if __name__ == '__main__':
    main()
