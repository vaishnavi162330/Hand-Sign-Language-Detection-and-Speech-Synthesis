import cv2
import mediapipe as mp
import time
import os
import numpy as np
import math
import string

def main():
    # 1. Setup MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
    mp_draw = mp.solutions.drawing_utils

    # 2. Setup Dataset Directories for Alphabets
    DATA_DIR = "dataset/alphabet"
    
    # Create A-Z list
    alphabets = list(string.ascii_uppercase)
    
    for letter in alphabets:
        os.makedirs(os.path.join(DATA_DIR, letter), exist_ok=True)

    # 3. Setup Camera
    cap = cv2.VideoCapture(0)
    
    # Configuration
    offset = 20
    imgSize = 300
    
    current_index = 0
    counter = 0
    collecting = False

    print("Alphabet Data Collection Tool Started!")
    print("Press SPACE to start capturing for the current letter.")

    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = cv2.flip(img, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # We will create a completely black canvas to draw ONLY the hand points
        imgCanvas = np.zeros_like(img)
        
        results = hands.process(img_rgb)
        
        # Display image for user to see themselves
        imgOutput = img.copy()

        if current_index < len(alphabets):
            current_letter = alphabets[current_index]
        else:
            current_letter = "DONE"

        if results.multi_hand_landmarks and current_letter != "DONE":
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw on the visual output
                mp_draw.draw_landmarks(imgOutput, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Draw ONLY the points on our blank canvas
                mp_draw.draw_landmarks(imgCanvas, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Calculate Bounding Box of the hand points
                h, w, c = img.shape
                x_min, y_min = w, h
                x_max, y_max = 0, 0
                
                for lm in hand_landmarks.landmark:
                    x, y = int(lm.x * w), int(lm.y * h)
                    x_min = min(x_min, x)
                    y_min = min(y_min, y)
                    x_max = max(x_max, x)
                    y_max = max(y_max, y)
                
                # Add padding to bounding box
                x_min = max(0, x_min - offset)
                y_min = max(0, y_min - offset)
                x_max = min(w, x_max + offset)
                y_max = min(h, y_max + offset)
                
                if y_max > y_min and x_max > x_min:
                    # Crop the points-only image
                    imgCrop = imgCanvas[y_min:y_max, x_min:x_max]
                    
                    # Create a standard 300x300 black background to hold the points nicely
                    imgPointsOnly = np.zeros((imgSize, imgSize, 3), np.uint8)
                    
                    # Center the cropped points into the 300x300 image
                    h_crop, w_crop, _ = imgCrop.shape
                    aspectRatio = h_crop / w_crop
                    
                    try:
                        if aspectRatio > 1:
                            k = imgSize / h_crop
                            w_cal = math.ceil(k * w_crop)
                            imgResize = cv2.resize(imgCrop, (w_cal, imgSize))
                            wGap = math.ceil((imgSize - w_cal) / 2)
                            imgPointsOnly[:, wGap:w_cal + wGap] = imgResize
                        else:
                            k = imgSize / w_crop
                            h_cal = math.ceil(k * h_crop)
                            imgResize = cv2.resize(imgCrop, (imgSize, h_cal))
                            hGap = math.ceil((imgSize - h_cal) / 2)
                            imgPointsOnly[hGap:h_cal + hGap, :] = imgResize
                            
                        # Show the points-only image being processed
                        cv2.imshow("Hand Points Only", imgPointsOnly)
                        
                        # Save if collecting state
                        if collecting:
                            save_path = f"{DATA_DIR}/{current_letter}/img_{counter}_{int(time.time())}.jpg"
                            cv2.imwrite(save_path, imgPointsOnly)
                            counter += 1
                            print(f"Captured {counter}/100 for letter {current_letter}")
                            
                            if counter >= 100:
                                collecting = False
                                counter = 0
                                current_index += 1
                                if current_index >= len(alphabets):
                                    print("Data Collection Complete for letters A to Z!")

                    except Exception as e:
                        print("Error during cropping/resizing:", e)

        # Status Overlay
        if current_letter != "DONE":
            if not collecting:
                cv2.putText(imgOutput, f"Letter: {current_letter} - Press SPACE to Capture", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(imgOutput, f"Letter: {current_letter} - Saving... {counter}/100", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(imgOutput, f"ALL LETTERS A-Z DONE!", (10, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
        cv2.imshow("Alphabet Data Collector", imgOutput)
        
        # Keyboard Input
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            if not collecting and current_letter != "DONE":
                collecting = True
                counter = 0
        elif key == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
