import cv2
import numpy as np
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("model.h5")

# Class names (must match your dataset folders)
class_names = ["metal", "organic", "paper", "plastic"]

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize and preprocess
    img = cv2.resize(frame, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)
    confidence = prediction[0][class_index] * 100

    label = f"{class_names[class_index]} ({confidence:.1f}%)"

    # Show prediction on frame
    cv2.putText(frame, label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

    cv2.imshow("Smart Waste Segregation - Webcam", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
