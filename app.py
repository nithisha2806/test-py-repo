from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
import base64
import os

app = Flask(__name__)

# Load trained AI model
model = tf.keras.models.load_model("model.h5")

# Classes used during model training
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

    # Decode image
    encoded = image_data.split(",")[1]
    nparr = np.frombuffer(
        base64.b64decode(encoded),
        np.uint8
    )
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Preprocessing
    img = cv2.resize(img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # AI prediction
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
        message=info.get(waste_type, "No info")
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )