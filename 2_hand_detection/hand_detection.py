import cv2

# Try different import methods
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
except AttributeError:
    # Alternative import for some MediaPipe versions
    import mediapipe.python.solutions as mp_solutions
    mp = mp_solutions
    mp_hands = mp_solutions.hands

print("MediaPipe loaded successfully!")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    
    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
    
    cv2.imshow("Hand Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()