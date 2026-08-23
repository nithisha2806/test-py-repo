import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("model.h5")

classes = ["plastic", "metal", "paper", "organic"]

cap = cv2.VideoCapture(0)

print("Press 'c' to capture")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Webcam", frame)

    key = cv2.waitKey(1) & 0xFF

    # Capture
    if key == ord('c'):
        print("Captured!")

        # Process image
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0
        img = np.reshape(img, (1, 224, 224, 3))

        # Predict
        pred = model.predict(img)
        class_index = np.argmax(pred)
        confidence = np.max(pred)

        label = f"{classes[class_index]} ({confidence*100:.2f}%)"

        # Show result on copied frame
        result_frame = frame.copy()
        cv2.putText(result_frame, label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

        # 👉 SHOW RESULT WINDOW (FREEZE HERE)
        cv2.imshow("Captured Result", result_frame)

        print("Press any key to continue...")

        cv2.waitKey(0)   # 🔥 THIS FREEZES IMAGE

        cv2.destroyWindow("Captured Result")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()