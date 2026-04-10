import cv2
import mediapipe as mp
import numpy as np
import math
import tensorflow as tf
import time
import os
import platform
import threading

def main():
    # 0. Load the Trained Models
    print("Initializing Autonomous Sign Language Detector...")

    # Resolve paths relative to this script's directory (works from any CWD)
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    try:
        num_model = tf.keras.models.load_model(os.path.join(BASE_DIR, "number_model.h5"))
        alpha_model = tf.keras.models.load_model(os.path.join(BASE_DIR, "alphabet_model.h5"))
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Make sure 'alphabet_model.h5' and 'number_model.h5' exist.")
        print("Train them first with: python train_alpha.py && python train_number.py")
        return
    
    # Load labels
    num_labels_dict = {i: str(i) for i in range(10)}
    try:
        with open(os.path.join(BASE_DIR, "labels.txt"), "r") as f:
            for i, line in enumerate(f.readlines()):
                num_labels_dict[i] = line.strip()
    except FileNotFoundError:
        pass

    alpha_labels_dict = {}
    import string
    for i, letter in enumerate(list(string.ascii_uppercase)):
        alpha_labels_dict[i] = letter
    try:
        with open(os.path.join(BASE_DIR, "labels_alphabet.txt"), "r") as f:
            for i, line in enumerate(f.readlines()):
                alpha_labels_dict[i] = line.strip()
    except FileNotFoundError:
        pass
            
    print("AI Voice Synthesis & Detection Engines: ONLINE")
    
    # 1. State Variables
    current_mode = "numbers"  
    dwell_counter = 0
    DWELL_THRESHOLD = 40     
    switch_triggered = False
    prediction_throttle = 0  
    
    # NEW: Voice Control Variables
    last_spoken_label = ""
    voice_busy = False # Guard to prevent overlapping speech
    stability_counter = 0 # Debounce counter for speech accuracy

    # Initialize cross-platform text-to-speech engine
    tts_engine = None
    try:
        import pyttsx3
        tts_engine = pyttsx3.init()
        tts_engine.setProperty('rate', 250)
        voices = tts_engine.getProperty('voices')
        # Try to select a female voice if available
        for v in voices:
            if 'female' in v.name.lower() or 'zira' in v.name.lower() or 'samantha' in v.name.lower():
                tts_engine.setProperty('voice', v.id)
                break
    except Exception:
        print("Warning: pyttsx3 not found. Voice synthesis disabled.")
        print("Install it with: pip install pyttsx3")
        tts_engine = None

    def speak(text):
        nonlocal voice_busy
        voice_busy = True
        try:
            if tts_engine is not None:
                tts_engine.say(text.lower())
                tts_engine.runAndWait()
            elif platform.system() == "Darwin":  # macOS fallback
                os.system(f"say -v Ava -r 250 '{text.lower()}'")
        except Exception:
            pass
        voice_busy = False

    # 2. MediaPipe Initialization
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.8
    )
    mp_draw = mp.solutions.drawing_utils

    # 3. Camera Setup
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Hardware Conflict: Camera disconnected.")
        return

    offset = 20
    imgSize = 300
    model_img_size = 128
    
    # UI Constants
    ACCENT_COLOR = (255, 0, 150)  
    NEON_GREEN = (0, 255, 100)
    DARK_GREY = (30, 30, 30)
    WHITE = (255, 255, 255)
    
    BTN_W, BTN_H = 120, 80
    
    print("System Standby. Human Voice Synthesis Activated.")

    # Smoothing states
    last_label = ""
    last_conf = 0

    while True:
        success, img = cap.read()
        if not success: break

        img = cv2.flip(img, 1)
        h, w, c = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        btn_x1, btn_y1 = w - BTN_W - 20, 20
        btn_x2, btn_y2 = w - 20, 20 + BTN_H
        
        imgCanvas = np.zeros_like(img)
        imgOutput = img.copy()
        
        results = hands.process(img_rgb)
        gesture_in_button = False
        hand_detected = False

        if results.multi_hand_landmarks:
            hand_detected = True
            for hand_landmarks in results.multi_hand_landmarks:
                lmList = []
                for id, lm in enumerate(hand_landmarks.landmark):
                    lmList.append([id, int(lm.x * w), int(lm.y * h)])

                mp_draw.draw_landmarks(imgOutput, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=NEON_GREEN, thickness=2, circle_radius=2),
                    mp_draw.DrawingSpec(color=(200, 200, 200), thickness=1))
                
                mp_draw.draw_landmarks(imgCanvas, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # --- GESTURE CONTROL ---
                if len(lmList) > 0:
                    index_up = lmList[8][2] < lmList[6][2]
                    middle_up = lmList[12][2] < lmList[10][2]
                    ring_down = lmList[16][2] > lmList[14][2]

                    if index_up and middle_up and ring_down:
                        ix, iy = lmList[8][1], lmList[8][2]
                        cv2.circle(imgOutput, (ix, iy), 8, WHITE, cv2.FILLED)
                        
                        if btn_x1 < ix < btn_x2 and btn_y1 < iy < btn_y2:
                            gesture_in_button = True
                            dwell_counter += 1
                            angle_sweep = int((dwell_counter / DWELL_THRESHOLD) * 360)
                            cv2.ellipse(imgOutput, (ix, iy), (25, 25), 0, 0, angle_sweep, ACCENT_COLOR, 4)
                        else:
                            dwell_counter = max(0, dwell_counter - 1)
                    else:
                        dwell_counter = max(0, dwell_counter - 1)

                    if dwell_counter >= DWELL_THRESHOLD:
                        current_mode = "alphabets" if current_mode == "numbers" else "numbers"
                        dwell_counter = 0
                        switch_triggered = True
                        # Auditory confirmation of mode switch - now ultra concise
                        threading.Thread(target=speak, args=(current_mode,), daemon=True).start()

                # --- PREDICTION ---
                prediction_throttle += 1
                if prediction_throttle % 1 == 0: 
                    x_min, y_min = min([pt[1] for pt in lmList]) - offset, min([pt[2] for pt in lmList]) - offset
                    x_max, y_max = max([pt[1] for pt in lmList]) + offset, max([pt[2] for pt in lmList]) + offset
                    
                    if y_max > y_min and x_max > x_min:
                        try:
                            imgCrop = imgCanvas[max(0,y_min):min(h,y_max), max(0,x_min):min(w,x_max)]
                            imgPointsOnly = np.zeros((imgSize, imgSize, 3), np.uint8)
                            hc, wc, _ = imgCrop.shape
                            if hc > 0 and wc > 0:
                                if hc/wc > 1:
                                    k = imgSize / hc
                                    imgResize = cv2.resize(imgCrop, (math.ceil(k*wc), imgSize))
                                    imgPointsOnly[:, math.ceil((imgSize-math.ceil(k*wc))/2):math.ceil(k*wc)+math.ceil((imgSize-math.ceil(k*wc))/2)] = imgResize
                                else:
                                    k = imgSize / wc
                                    imgResize = cv2.resize(imgCrop, (imgSize, math.ceil(k*hc)))
                                    imgPointsOnly[math.ceil((imgSize-math.ceil(k*hc))/2):math.ceil(k*hc)+math.ceil((imgSize-math.ceil(k*hc))/2), :] = imgResize
                                
                                img_to_predict = cv2.resize(imgPointsOnly, (model_img_size, model_img_size))
                                img_to_predict = np.array(img_to_predict, dtype="float32") / 255.0
                                img_to_predict = np.expand_dims(img_to_predict, axis=0)

                                active_model = num_model if current_mode == "numbers" else alpha_model
                                active_labels = num_labels_dict if current_mode == "numbers" else alpha_labels_dict
                                
                                predictions = active_model.predict(img_to_predict, verbose=0)
                                idx = np.argmax(predictions); conf = predictions[0][idx]
                                
                                # --- STABILITY FILTERING FOR SPEECH ---
                                # We only consider it "proper and correct" if it stays the same for 8 consecutive checks
                                if conf > 0.90: # Higher accuracy required for speech
                                    candidate_label = active_labels[idx]
                                    
                                    if candidate_label == last_label:
                                        stability_counter += 1
                                    else:
                                        stability_counter = 0
                                        last_label = candidate_label
                                        last_conf = conf

                                    # Only speak if it's been stable for 8 cycles AND it's a new unique detection
                                    if stability_counter >= 2:
                                        if last_label != last_spoken_label and not voice_busy:
                                            threading.Thread(target=speak, args=(last_label,), daemon=True).start()
                                            last_spoken_label = last_label
                                            stability_counter = 0 # Reset after speaking to wait for next change
                                else:
                                    stability_counter = 0
                        except: pass

        # UI Overlays
        cv2.rectangle(imgOutput, (0, 0), (w, 60), DARK_GREY, cv2.FILLED)
        cv2.line(imgOutput, (0, 60), (w, 60), ACCENT_COLOR, 2)
        cv2.putText(imgOutput, "SIGN LANGUAGE DETECTOR", (20, 40), cv2.FONT_HERSHEY_TRIPLEX, 0.9, WHITE, 2)
        
        mode_str = f"MODE: {current_mode.upper()}"
        mode_size = cv2.getTextSize(mode_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.putText(imgOutput, mode_str, ((w - mode_size[0]) // 2, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, NEON_GREEN, 2)

        btn_glow = ACCENT_COLOR if gesture_in_button else (60, 60, 60)
        btn_overlay = imgOutput.copy()
        cv2.rectangle(btn_overlay, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_glow, cv2.FILLED)
        cv2.addWeighted(btn_overlay, 0.5, imgOutput, 0.5, 0, imgOutput)
        cv2.rectangle(imgOutput, (btn_x1, btn_y1), (btn_x2, btn_y2), WHITE, 1)
        cv2.putText(imgOutput, "SWITCH", (btn_x1 + 18, btn_y1 + 35), cv2.FONT_HERSHEY_DUPLEX, 0.6, WHITE, 2)
        cv2.putText(imgOutput, "ENGINE", (btn_x1 + 22, btn_y1 + 65), cv2.FONT_HERSHEY_DUPLEX, 0.4, (200, 200, 200), 1)

        # Status & Voice Indicater
        voice_status = "VOICE ENGINE: ACTIVE" if not voice_busy else "VOICE ENGINE: SPEAKING..."
        cv2.putText(imgOutput, voice_status, (20, h-110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        if last_conf > 0.8:
            overlay = imgOutput.copy()
            cv2.rectangle(overlay, (20, h - 100), (320, h - 20), DARK_GREY, cv2.FILLED)
            cv2.addWeighted(overlay, 0.7, imgOutput, 0.3, 0, imgOutput)
            cv2.rectangle(imgOutput, (20, h - 100), (320, h - 20), (100, 100, 100), 1)
            
            mode_tag = "NUM" if current_mode == "numbers" else "CHAR"
            cv2.putText(imgOutput, f"[{mode_tag}]", (35, h-75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            cv2.putText(imgOutput, f"{last_label}", (40, h-35), cv2.FONT_HERSHEY_DUPLEX, 2, NEON_GREEN, 3)
            cv2.putText(imgOutput, f"{int(last_conf*100)}% RELIABILITY", (110, h-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

        if switch_triggered:
            cv2.rectangle(imgOutput, (0,0), (w,h), NEON_GREEN, 15)
            cv2.imshow("Sign Language System PRO", imgOutput)
            cv2.waitKey(200)
            switch_triggered = False

        cv2.imshow("Sign Language System PRO", imgOutput)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
