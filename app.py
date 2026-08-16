from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from predict import predict_image

import os


app = Flask(__name__)


# =========================
# CONFIGURATION
# =========================

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# =========================
# HOME PAGE
# =========================

@app.route("/")
def home():

    return render_template("index.html")


# =========================
# ABOUT PAGE
# =========================

@app.route("/about")
def about():

    return render_template("about.html")


# =========================
# FEATURES PAGE
# =========================

@app.route("/features")
def features():

    return render_template("features.html")


# =========================
# DETECTION PAGE
# =========================

@app.route("/detection")
def detection():

    return render_template("detection.html")


# =========================
# PREDICTION
# =========================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return render_template(
            "detection.html",
            error="Please select an image."
        )


    file = request.files["image"]


    if file.filename == "":

        return render_template(
            "detection.html",
            error="Please select an image."
        )


    filename = secure_filename(file.filename)


    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )


    file.save(file_path)


    try:

        result = predict_image(file_path)

        prediction = result
        confidence = None


        # If predict.py returns:
        # (prediction, confidence)

        if isinstance(result, tuple):

            prediction = result[0]

            if len(result) > 1:

                confidence = result[1]


        # If predict.py returns dictionary

        elif isinstance(result, dict):

            prediction = result.get(
                "prediction",
                result.get("label", "Unknown")
            )

            confidence = result.get(
                "confidence"
            )


        return render_template(

            "detection.html",

            prediction=prediction,

            confidence=confidence

        )


    except Exception as e:

        return render_template(

            "detection.html",

            error=str(e)

        )


# =========================
# RUN APPLICATION
# =========================

if __name__ == "__main__":

    print("\n================================")
    print("   FAKE EARBUDS DETECTION AI")
    print("================================")
    print("\nWebsite:")
    print("http://127.0.0.1:5000")

    app.run(
        debug=True
    )