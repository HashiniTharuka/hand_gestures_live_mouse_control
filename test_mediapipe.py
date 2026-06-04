import mediapipe as mp
print(f"MediaPipe version: {mp.__version__}")
print(f"Has solutions: {hasattr(mp, 'solutions')}")
if hasattr(mp, 'solutions'):
    print(f"Has hands: {hasattr(mp.solutions, 'hands')}")
    print("✅ MediaPipe working correctly!")
else:
    print("❌ Still having issues")