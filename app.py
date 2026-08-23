from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import base64
import os

app = Flask(__name__)

# Recreate the same CNN architecture used during training
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(4, activation="softmax")
])

# Load trained weights from model.h5
model.load_weights("model.h5")

CLASS_NAMES = ["glass", "metal", "organic", "plastic"]


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/detect")
def detect():
    return render_template("detect.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    image_data = data["image"]

    encoded = image_data.split(",")[1]

    nparr = np.frombuffer(
        base64.b64decode(encoded),
        np.uint8
    )

    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    img = cv2.resize(img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    predictions = model.predict(img, verbose=0)

    class_index = int(np.argmax(predictions))
    confidence = float(predictions[0][class_index]) * 100

    return jsonify({
        "class": CLASS_NAMES[class_index],
        "confidence": round(confidence, 2)
    })


@app.route("/result")
def result():
    waste_type = request.args.get("type")

    info = {
        "plastic": "Plastic is non-biodegradable and harmful. Please recycle it.",
        "metal": "Metal is recyclable and reusable.",
        "glass": "Glass is recyclable and reusable.",
        "organic": "Organic waste can be composted."
    }

    return render_template(
        "result.html",
        waste=waste_type,
        message=info.get(waste_type, "No information available")
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)