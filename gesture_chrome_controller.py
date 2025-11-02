"""
gesture_chrome_controller.py

MODIFIED to use a trained ML model for gesture recognition.
This is STEP 3. It requires 'gesture_model.joblib' to exist.

Requirements:
    pip install mediapipe opencv-python pyautogui pillow scikit-learn pandas joblib
"""

import cv2
import mediapipe as mp
import time
import pyautogui
import threading
import platform
import joblib  # For loading the model
import numpy as np  # For array manipulation
from tkinter import *
from tkinter import ttk

# -------- Configuration & utility functions --------
DEFAULT_COOLDOWN = 1.2  # seconds between same-gesture triggers

SYSTEM = platform.system()
MOD = "command" if SYSTEM == "Darwin" else "ctrl"

# default gesture -> hotkey mapping (editable in UI)
# --- IMPORTANT: These labels MUST match the labels in collect_data.py ---
DEFAULT_MAPPINGS = {
    "MIDDLE_ONLY": [MOD, "w"],        # close tab
    "INDEX_ONLY": [MOD, "t"],         # new tab
    "PALM_OPEN": [MOD, "n"],          # new window
    "THUMB_ONLY": [MOD, "shift", "n"],  # incognito
    "BACKGROUND": None                # Do nothing for 'BACKGROUND'
}

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --- This function MUST be identical to the one in collect_data.py ---
def normalize_landmarks(hand_landmarks):
    """
    Normalizes hand landmarks to be relative to the wrist
    and scaled based on hand size. Returns a flat list of 63 values.
    """
    relative_coords = []
    wrist = hand_landmarks.landmark[0]

    for lm in hand_landmarks.landmark:
        relative_coords.append(lm.x - wrist.x)
        relative_coords.append(lm.y - wrist.y)
        relative_coords.append(lm.z - wrist.z)

    # Avoid division by zero if hand is not detected properly
    max_val = max(map(abs, relative_coords))
    if max_val == 0:
        return [0.0] * 63

    normalized_coords = [coord / max_val for coord in relative_coords]

    return normalized_coords

# Press hotkey using pyautogui (list of keys)
def perform_hotkey(keys):
    if keys is None:  # Handle 'BACKGROUND' or unmapped gestures
        return
    try:
        pyautogui.hotkey(*keys)
    except Exception as e:
        print(f"Error sending hotkey {keys}: {e}")

# -------- Main Gesture Controller Thread --------
class GestureController(threading.Thread):
    def __init__(self, mappings, cooldown=DEFAULT_COOLDOWN, show_preview=True):
        super().__init__()
        self.mappings = mappings
        self.cooldown = cooldown
        self.show_preview = show_preview

        self._running = False
        self._last_trigger = {}  # gesture_name -> last timestamp

        # For video overlay info
        self.current_gesture = None
        self.last_frame = None

        # --- Dwell Time configuration ---
        self.DWELL_TIME = 0.3  # seconds to hold a gesture
        self.current_detected_gesture = None
        self.gesture_start_time = None
        self.gesture_confirmed = False

        # --- Load the ML Model ---
        try:
            self.model = joblib.load('gesture_model.joblib')
            print("ML model 'gesture_model.joblib' loaded successfully.")
        except FileNotFoundError:
            print("Error: 'gesture_model.joblib' not found.")
            print("Please run train_model.py first to create this file!")
            self.model = None
            self._running = False  # Don't allow running without a model
        except Exception as e:
            print(f"An error occurred loading the model: {e}")
            self.model = None
            self._running = False

    def start_controller(self):
        if not self.model:
            print("Cannot start: Model is not loaded.")
            return

        if not self._running:
            self._running = True
            if not self.is_alive():
                self.start()

    def stop_controller(self):
        self._running = False

    def run(self):
        if not self.model:
            print("ERROR: Model not loaded!")
            return  # Stop if model isn't loaded

        print("Opening camera with DirectShow backend...")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        if not cap.isOpened():
            print("ERROR: Failed to open camera!")
            self._running = False
            return
        
        print("Camera opened successfully!")
        
        # Create and position window
        window_name = "Gesture Controller Preview"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(window_name, 100, 100)
        cv2.resizeWindow(window_name, 800, 600)
        print(f"Window '{window_name}' created at position (100, 100)")
        
        with mp_hands.Hands(
            model_complexity=1,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        ) as hands:
            while self._running and cap.isOpened():
                success, frame = cap.read()
                if not success:
                    print("Warning: Camera read failed, continuing...")
                    time.sleep(0.1)
                    continue

                img = cv2.flip(frame, 1)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)

                gesture_label = "BACKGROUND"  # Default to background

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # --- ML PREDICTION ---
                    # 1. Normalize landmarks
                    features = normalize_landmarks(hand_landmarks)

                    # 2. Predict
                    # Model expects a 2D array, so we wrap features in a list
                    prediction = self.model.predict([features])
                    gesture_label = prediction[0]  # Get the first (only) prediction
                    # ---------------------

                # --- Dwell Time Logic (same as before) ---
                now = time.time()

                if gesture_label != self.current_detected_gesture:
                    self.current_detected_gesture = gesture_label
                    self.gesture_start_time = now
                    self.gesture_confirmed = False

                if self.current_detected_gesture != "BACKGROUND" and not self.gesture_confirmed:
                    if (now - self.gesture_start_time) > self.DWELL_TIME:
                        self.gesture_confirmed = True

                        if self.current_detected_gesture in self.mappings:
                            last_trigger_time = self._last_trigger.get(self.current_detected_gesture, 0)

                            if (now - last_trigger_time) > self.cooldown:
                                print(f"Triggering: {self.current_detected_gesture}")
                                keys = self.mappings.get(self.current_detected_gesture)  # Use .get for safety
                                perform_hotkey(keys)
                                self._last_trigger[self.current_detected_gesture] = now

                # --- End of Dwell Logic ---

                # Update overlay text
                display_text = f"Gesture: {self.current_detected_gesture or 'None'}"
                if self.gesture_confirmed and self.current_detected_gesture != "BACKGROUND":
                    color = (0, 255, 0)  # Green
                elif self.current_detected_gesture != "BACKGROUND":
                    color = (0, 0, 255)  # Red
                else:
                    color = (255, 255, 0)  # Cyan for 'BACKGROUND'

                cv2.putText(img, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                cv2.putText(img, "Press 'q' in window OR use UI to stop", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

                self.current_gesture = self.current_detected_gesture
                self.last_frame = img

                if self.show_preview:
                    cv2.imshow(window_name, img)
                    
                    # Force window to stay visible initially
                    if hasattr(self, '_frame_count'):
                        self._frame_count += 1
                    else:
                        self._frame_count = 1
                    
                    if self._frame_count < 10 or self._frame_count % 60 == 0:
                        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self._running = False
                        break
                else:
                    time.sleep(0.01)

        cap.release()
        cv2.destroyAllWindows()
        self._running = False

# -------- Tkinter UI (Modified to show all gestures from map) --------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Gesture → Chrome Controller (ML Edition)")
        root.geometry("420x400")  # Made slightly taller
        root.resizable(False, False)

        self.mappings = DEFAULT_MAPPINGS.copy()
        self.cooldown = DEFAULT_COOLDOWN
        # Initialize controller, it will load the model
        self.controller = GestureController(self.mappings, cooldown=self.cooldown)

        # UI elements
        Label(root, text="Gesture Controller (ML Model Edition)", wraplength=380).pack(pady=8)

        self.status_var = StringVar(value="Stopped")
        if not self.controller.model:
             self.status_var.set("Error: Model not found!")
        self.status_label = Label(root, textvariable=self.status_var, fg="red", font=("Arial", 11, "bold"))
        self.status_label.pack()

        # Start / Stop Buttons
        frame_buttons = Frame(root)
        frame_buttons.pack(pady=6)
        self.start_btn = Button(frame_buttons, text="Start", command=self.start)
        self.start_btn.grid(row=0, column=0, padx=6)
        self.stop_btn = Button(frame_buttons, text="Stop", command=self.stop, state=DISABLED)
        self.stop_btn.grid(row=0, column=1, padx=6)
        
        # Disable start if model failed to load
        if not self.controller.model:
            self.start_btn.config(state=DISABLED)

        # Cooldown slider
        Label(root, text="Gesture cooldown (seconds)").pack()
        self.cool_var = DoubleVar(value=self.cooldown)
        self.cool_slider = Scale(root, variable=self.cool_var, from_=0.2, to=3.0, resolution=0.1, orient=HORIZONTAL, length=300)
        self.cool_slider.pack(pady=6)

        # Mappings editor
        Label(root, text="Mappings (comma-separated keys, e.g. ctrl,shift,n)").pack(pady=(8, 0))
        self.mapping_entries = {}
        mappings_frame = Frame(root)
        mappings_frame.pack(pady=4)

        row = 0
        # Dynamically create entries from the keys in DEFAULT_MAPPINGS
        for gesture in DEFAULT_MAPPINGS.keys():
            if gesture == "BACKGROUND": # No need to map background
                continue
            Label(mappings_frame, text=gesture.replace("_", " ").title(), width=14, anchor="w").grid(row=row, column=0, padx=4, pady=2)
            e = Entry(mappings_frame, width=28)
            e.grid(row=row, column=1, padx=4, pady=2)
            e.insert(0, ",".join(self.mappings.get(gesture, [])))
            self.mapping_entries[gesture] = e
            row += 1

        # Preview / info
        self.gesture_var = StringVar(value="None")
        Label(root, text="Detected gesture (live):").pack(pady=(8, 0))
        Label(root, textvariable=self.gesture_var, font=("Arial", 12)).pack()

        # Apply button
        Button(root, text="Apply settings", command=self.apply_settings).pack(pady=8)

        # Tip
        Label(root, text="Tip: Hold a clear gesture for ~0.3s to trigger.", wraplength=380, fg="gray").pack(pady=4)

        # Periodic UI update to show current gesture and status
        self.update_ui()

    def start(self):
        # update cooldown and mappings first
        self.apply_settings()
        self.controller.cooldown = float(self.cool_var.get())
        self.controller.mappings = self.mappings

        self.controller.start_controller()
        self.status_var.set("Running")
        self.status_label.config(fg="green")
        self.start_btn.config(state=DISABLED)
        self.stop_btn.config(state=NORMAL)

    def stop(self):
        self.controller.stop_controller()
        self.status_var.set("Stopping...")
        self.status_label.config(fg="orange")
        # ensure buttons update after thread stops
        self.root.after(500, self._update_after_stop)

    def _update_after_stop(self):
        if not self.controller._running:
            self.status_var.set("Stopped")
            self.status_label.config(fg="red")
            self.start_btn.config(state=NORMAL)
            self.stop_btn.config(state=DISABLED)
            # recreate a fresh controller to allow restart
            self.controller = GestureController(self.mappings, cooldown=self.cool_var.get())
            # Handle case where model was missing
            if not self.controller.model:
                 self.status_var.set("Error: Model not found!")
                 self.start_btn.config(state=DISABLED)

        else:
            # still running — try again
            self.root.after(300, self._update_after_stop)

    def apply_settings(self):
        # read mapping entries and convert to list-of-keys
        new_map = {"BACKGROUND": None} # Start with background
        for k, entry in self.mapping_entries.items():
            txt = entry.get().strip()
            if not txt:
                new_map[k] = None # Set to None if blank
                continue
            keys = [x.strip() for x in txt.split(",") if x.strip()]
            new_map[k] = keys

        self.mappings = new_map  # Replace old map

        # update cooldown
        try:
            self.cooldown = float(self.cool_var.get())
        except:
            self.cooldown = DEFAULT_COOLDOWN
            self.cool_var.set(DEFAULT_COOLDOWN)

        # if controller exists, update live
        if hasattr(self, "controller"):
            self.controller.mappings = self.mappings
            self.controller.cooldown = self.cooldown

    def update_ui(self):
        # update detected gesture field from controller
        if self.controller._running:
            gesture = self.controller.current_gesture or "None"
            self.gesture_var.set(gesture)
        else:
            self.gesture_var.set("None")
        # keep UI loop alive
        self.root.after(120, self.update_ui)

def main():
    root = Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.controller.stop_controller(), root.destroy()))
    root.mainloop()

if __name__ == "__main__":
    main()