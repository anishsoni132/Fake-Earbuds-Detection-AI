import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

MODEL_PATH = "model/fake_earbuds_model.keras"

# Load trained AI model
model = load_model(MODEL_PATH)

print("AI model loaded successfully!")


def predict_image(image_path):

    # Model ka input size
    height = model.input_shape[1]
    width = model.input_shape[2]

    # Image open karo
    image = Image.open(image_path).convert("RGB")

    # Model ke size mein resize
    image = image.resize((width, height))

    # Image ko NumPy array mein convert
    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    # Batch dimension add
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # AI prediction
    prediction = model.predict(
        image_array,
        verbose=0
    )[0][0]

    # IMPORTANT:
    # train.py mein:
    # Fake = 0
    # Original = 1

    if prediction >= 0.5:

        result = "ORIGINAL"
        confidence = prediction * 100

    else:

        result = "FAKE"
        confidence = (1 - prediction) * 100

    return result, confidence


# Test karne ke liye:
if __name__ == "__main__":

    print("\nFake Earbuds AI Prediction")
    print("--------------------------")

    image_path = input(
        "Image ka path enter karo: "
    )

    try:

        result, confidence = predict_image(
            image_path
        )

        print("\nResult:", result)
        print(
            "Confidence:",
            round(confidence, 2),
            "%"
        )

    except Exception as e:

        print("\nError:")
        print(e)