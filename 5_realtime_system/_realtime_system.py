import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import joblib
import os
import time

print("=" * 50)
print("REAL-TIME GESTURE MOUSE CONTROL")
print("=" * 50)

# Check if model exists
if not os.path.exists("gesture_model.pkl"):
    print("ERROR: Model not found!")
    print("First train the model: python 4_training/train_model.py")
    exit(1)

# Load trained model
print("Loading trained model...")
model = joblib.load("gesture_model.pkl")
print("Model loaded successfully!")

# Setup camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Screen size
screen_w, screen_h = pyautogui.size()
print(f"Screen size: {screen_w} x {screen_h}")

# Smoothing variables
prev_x, prev_y = 0, 0
smoothing = 5

# Click debounce
last_click_time = 0
click_delay = 0.3

print("\n🎮 GESTURE CONTROLS:")
print("   Point    → Move mouse")
print("   Fist     → Left click")
print("   Victory  → Right click")
print("   Pinch    → Scroll")
print("   OpenPalm → No action")
print("\nPress ESC to quit")
print("=" * 50)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    
    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            
            # Extract 63 features
            features = []
            for lm in hand.landmark:
                features.extend([lm.x, lm.y, lm.z])
            
            # Predict gesture
            gesture = model.predict([features])[0]
            
            # Display gesture on screen
            cv2.putText(frame, f"Gesture: {gesture}", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Get index finger tip for position
            index_tip = hand.landmark[8]
            thumb_tip = hand.landmark[4]
            
            # Calculate pinch distance
            pinch_dist = np.sqrt((index_tip.x - thumb_tip.x)**2 + 
                                (index_tip.y - thumb_tip.y)**2)
            
            # ===== ACTION MAPPING =====
            if gesture == "Point":  # Move mouse
                x = np.interp(index_tip.x, (0, 1), (0, screen_w))
                y = np.interp(index_tip.y, (0, 1), (0, screen_h))
                
                # Smooth movement
                curr_x = prev_x + (x - prev_x) / smoothing
                curr_y = prev_y + (y - prev_y) / smoothing
                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y
                
                cv2.putText(frame, "MOVING", (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            elif gesture == "Fist":  # Left click
                current_time = time.time()
                if current_time - last_click_time > click_delay:
                    pyautogui.click()
                    last_click_time = current_time
                    cv2.putText(frame, "LEFT CLICK", (50, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            elif gesture == "Victory":  # Right click
                current_time = time.time()
                if current_time - last_click_time > click_delay:
                    pyautogui.rightClick()
                    last_click_time = current_time
                    cv2.putText(frame, "RIGHT CLICK", (50, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            elif gesture == "Pinch":  # Scroll
                scroll_amount = int((0.05 - pinch_dist) * 500)
                if abs(scroll_amount) > 10:
                    pyautogui.scroll(scroll_amount)
                    cv2.putText(frame, f"SCROLL: {scroll_amount}", (50, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            elif gesture == "OpenPalm":  # No action
                cv2.putText(frame, "IDLE", (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    
    cv2.imshow("Gesture Mouse Control", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
print("\n✅ Application closed")