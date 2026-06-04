import cv2

print("Testing webcam...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Cannot open webcam")
    print("Fix: Close other apps using camera (Zoom, Teams)")
    exit(1)

print("Webcam working! Press ESC to quit")

while True:
    ret, frame = cap.read()
    if ret:
        cv2.imshow("Camera Test", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
print("Camera test complete")