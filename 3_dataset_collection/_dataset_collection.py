import cv2
import mediapipe as mp
import csv
import time
import os

# ===== CONFIGURATION =====
GESTURES = ["Fist", "OpenPalm", "Point", "Victory", "Pinch"]
SAMPLES_PER_GESTURE = 200  # Number of samples per gesture

print("=" * 50)
print("DATASET COLLECTION")
print("=" * 50)
print(f"Gestures to collect: {GESTURES}")
print(f"Samples per gesture: {SAMPLES_PER_GESTURE}")
print("=" * 50)

# Setup camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Setup MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Create CSV file
csv_file = "gesture_data.csv"
file_exists = os.path.isfile(csv_file)

file = open(csv_file, "a", newline="")
writer = csv.writer(file)

# Write header if file is new
if not file_exists:
    header = []
    for i in range(21):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")
    writer.writerow(header)
    print(f"Created new file: {csv_file}")

# Collect each gesture
for gesture in GESTURES:
    print(f"\n>>> Collecting: {gesture} <<<")
    print("Get ready...")
    time.sleep(2)
    
    count = 0
    while count < SAMPLES_PER_GESTURE:
        ret, frame = cap.read()
        if not ret:
            continue
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        
        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                
                # Extract landmarks (63 values)
                row = []
                for lm in hand.landmark:
                    row.extend([lm.x, lm.y, lm.z])
                row.append(gesture)
                
                writer.writerow(row)
                count += 1
                print(f"  {gesture}: {count}/{SAMPLES_PER_GESTURE}")
                time.sleep(0.05)  # Small delay between samples
        
        # Display progress
        cv2.putText(frame, f"{gesture}: {count}/{SAMPLES_PER_GESTURE}", 
                   (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Collect Dataset", frame)
        
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to cancel
            break
    
    print(f"✓ Completed: {gesture}")

# Cleanup
file.close()
cap.release()
cv2.destroyAllWindows()
print(f"\n✅ DATASET CREATED: {csv_file}")
print(f"   Total samples: {len(GESTURES) * SAMPLES_PER_GESTURE}")