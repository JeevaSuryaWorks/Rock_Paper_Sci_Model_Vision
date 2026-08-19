import os
import random
import re

import numpy as np
from PIL import Image
from flask import Flask, jsonify, render_template, request
from tensorflow.keras.models import load_model


# ---------------------------------------------------------
# Flask application configuration
# ---------------------------------------------------------

app = Flask(__name__)

MODEL_PATH = r"C:\Users\ELCOT\Documents\JS_Corp\IPS Tech\Keras_1\Model RPS\keras_model.h5"
LABELS_PATH = r"C:\Users\ELCOT\Documents\JS_Corp\IPS Tech\Keras_1\Model RPS\labels.txt"

# Teachable Machine image models commonly use 224x224 images.
IMAGE_SIZE = (224, 224)

# Global model variables
model = None
class_names = []


# ---------------------------------------------------------
# Load labels
# ---------------------------------------------------------

def load_labels():
    """
    Load class labels from labels.txt.

    Example:
        0 Rock
        1 Paper
        2 Scissors
    """

    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(
            f"Labels file not found: {LABELS_PATH}"
        )

    labels = []

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            # Teachable Machine commonly generates:
            # "0 Rock"
            # "1 Paper"
            # "2 Scissors"

            match = re.match(r"^\d+\s+(.+)$", line)

            if match:
                label = match.group(1).strip()
            else:
                label = line

            labels.append(label)

    if not labels:
        raise ValueError("No labels found in labels.txt")

    return labels


# ---------------------------------------------------------
# Load Keras model
# ---------------------------------------------------------

def initialize_model():
    """
    Load the Keras model and class labels.
    """

    global model
    global class_names

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Keras model not found: {MODEL_PATH}"
        )

    print("Loading Keras model...")

    model = load_model(MODEL_PATH, compile=False)

    print("Model loaded successfully.")

    class_names = load_labels()

    print("Classes:", class_names)

    # Display model input shape for debugging.
    print("Model input shape:", model.input_shape)


# ---------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------

def preprocess_image(image):
    """
    Convert the uploaded image into the format expected
    by the Teachable Machine model.
    """

    # Convert to RGB.
    image = image.convert("RGB")

    # Resize to model input dimensions.
    image = image.resize(IMAGE_SIZE)

    # Convert image to NumPy array.
    image_array = np.asarray(image, dtype=np.float32)

    # Add batch dimension.
    image_array = np.expand_dims(image_array, axis=0)

    # Teachable Machine image models commonly normalize
    # pixels from [0, 255] to [-1, 1].
    image_array = (image_array / 127.5) - 1.0

    return image_array


# ---------------------------------------------------------
# Normalize predicted label
# ---------------------------------------------------------

def normalize_gesture(label):
    """
    Convert different possible model labels into one
    of the standard game choices.
    """

    label = label.lower().strip()

    if "rock" in label:
        return "rock"

    if "paper" in label:
        return "paper"

    if "scissor" in label:
        return "scissors"

    return label


# ---------------------------------------------------------
# Determine game result
# ---------------------------------------------------------

def determine_winner(player, computer):
    """
    Determine the winner of the Rock-Paper-Scissors game.
    """

    if player == computer:
        return "draw"

    winning_moves = {
        "rock": "scissors",
        "paper": "rock",
        "scissors": "paper"
    }

    if winning_moves.get(player) == computer:
        return "player"

    return "computer"


# ---------------------------------------------------------
# Home page
# ---------------------------------------------------------

@app.route("/")
def index():
    """
    Render the main game page.
    """

    return render_template("index.html")


# ---------------------------------------------------------
# Prediction API
# ---------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    """
    Receive a captured webcam image and classify it.
    """

    try:

        # Check that an image was uploaded.
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image was uploaded."
            }), 400

        image_file = request.files["image"]

        if image_file.filename == "":
            return jsonify({
                "success": False,
                "error": "Empty image file."
            }), 400

        # Open image using Pillow.
        image = Image.open(image_file.stream)

        # Preprocess image.
        processed_image = preprocess_image(image)

        # Run model prediction.
        predictions = model.predict(
            processed_image,
            verbose=0
        )

        # Get highest probability.
        prediction_index = int(
            np.argmax(predictions[0])
        )

        confidence = float(
            predictions[0][prediction_index]
        )

        # Prevent invalid class index.
        if prediction_index >= len(class_names):
            return jsonify({
                "success": False,
                "error": "Model output does not match labels."
            }), 500

        # Get original model label.
        original_label = class_names[prediction_index]

        # Convert to standard game gesture.
        player_move = normalize_gesture(original_label)

        # Validate gesture.
        valid_moves = {
            "rock",
            "paper",
            "scissors"
        }

        if player_move not in valid_moves:

            return jsonify({
                "success": False,
                "error": (
                    f"Unknown gesture detected: "
                    f"{original_label}"
                )
            }), 400

        # Computer randomly selects a move.
        computer_move = random.choice(
            list(valid_moves)
        )

        # Determine winner.
        winner = determine_winner(
            player_move,
            computer_move
        )

        # Convert winner into human-readable text.
        if winner == "player":
            result = "You Win!"

        elif winner == "computer":
            result = "Computer Wins!"

        else:
            result = "It's a Draw!"

        return jsonify({
            "success": True,
            "gesture": player_move,
            "original_label": original_label,
            "confidence": round(confidence * 100, 2),
            "computer": computer_move,
            "winner": winner,
            "result": result
        })

    except Exception as error:

        print("Prediction error:", error)

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# ---------------------------------------------------------
# Health check
# ---------------------------------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "classes": class_names
    })


# ---------------------------------------------------------
# Application startup
# ---------------------------------------------------------

if __name__ == "__main__":

    try:

        initialize_model()

        print("-----------------------------------------")
        print("Rock Paper Scissors AI")
        print("-----------------------------------------")
        print("Open: http://127.0.0.1:5000")
        print("-----------------------------------------")

        app.run(
            host="127.0.0.1",
            port=5000,
            debug=True
        )

    except Exception as error:

        print("-----------------------------------------")
        print("ERROR: Application could not start.")
        print("-----------------------------------------")
        print(error)
        print("-----------------------------------------")