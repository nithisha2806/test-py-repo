import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# Load model
model = tf.keras.models.load_model("model.h5")

class_names = ["metal", "organic", "paper", "plastic"]

# Ask user for image path
image_path = input("Enter image path: ")

# Read image
img = cv2.imread(image_path)

if img is None:
    print("Image not found. Check path.")
    exit()

# Resize and preprocess
img_resized = cv2.resize(img, (128,128))
img_normalized = img_resized / 255.0
img_input = np.expand_dims(img_normalized, axis=0)

# Predict
prediction = model.predict(img_input)
class_index = np.argmax(prediction)
confidence = prediction[0][class_index] * 100

# Print result
print(f"\nPredicted Class: {class_names[class_index]}")
print(f"Confidence: {confidence:.2f}%")

# Show image with result
cv2.putText(img, f"{class_names[class_index]} ({confidence:.1f}%)",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0,255,0), 2)

cv2.imshow("Prediction Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
