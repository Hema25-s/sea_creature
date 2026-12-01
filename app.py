import os
import uuid
import numpy as np

from pathlib import Path
from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename


# ==========================================
# 1. FLASK APPLICATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TEMPLATE_DIR = BASE_DIR / "templates"

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

MODEL_PATH = BASE_DIR / "sea_creature_cnn.keras"

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR)
)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD TRAINED CNN MODEL
# ==========================================

print("Loading Sea Creature CNN Model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = load_model(
    str(MODEL_PATH),
    compile=False
)

print("CNN Model Loaded Successfully!")

print("Model Input Shape:", model.input_shape)

print("Model Output Shape:", model.output_shape)


# ==========================================
# 3. CLASS NAMES
# ==========================================

class_names = [
    "Crabs",
    "Dolphin",
    "Eel",
    "Fish",
    "Jelly Fish"
]

if model.output_shape[-1] != len(class_names):

    raise ValueError(
        "Model output count does not match class names."
    )


# ==========================================
# 4. ALLOWED FILE EXTENSIONS
# ==========================================

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png"
}


def allowed_file(filename):

    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# 5. HEALTH CHECK
# ==========================================

@app.route("/health")
def health():

    return {
        "status": "success",
        "message": "Sea Creature CNN Application is running"
    }


# ==========================================
# 6. HOME ROUTE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    image_path = None

    confidence = None

    error = None

    if request.method == "POST":

        file = request.files.get("image")

        if not file or file.filename == "":

            error = "Please select an image."

        elif not allowed_file(file.filename):

            error = "Upload JPG, JPEG or PNG images only."

        else:

            filename = None

            try:

                # ==================================
                # SAVE UPLOADED IMAGE
                # ==================================

                original_name = secure_filename(
                    file.filename
                )

                filename = (
                    str(uuid.uuid4())
                    + "_"
                    + original_name
                )

                filepath = (
                    UPLOAD_FOLDER / filename
                )

                # ==================================
                # IMAGE PREPROCESSING
                # ==================================

                img = Image.open(file.stream)

                img.verify()

                img = Image.open(file.stream)

                input_shape = model.input_shape

                height = input_shape[1]

                width = input_shape[2]

                channels = input_shape[3]

                if channels == 1:

                    img = img.convert("L")

                elif channels == 3:

                    img = img.convert("RGB")

                else:

                    raise ValueError(
                        "Unsupported image channel count."
                    )

                img = img.resize(
                    (width, height)
                )

                img = np.array(
                    img,
                    dtype=np.float32
                )

                if channels == 1:

                    img = np.expand_dims(
                        img,
                        axis=-1
                    )

                img = np.expand_dims(
                    img,
                    axis=0
                )

                # ==================================
                # NORMALIZATION
                # ==================================

                has_rescaling = any(
                    layer.__class__.__name__ == "Rescaling"
                    for layer in model.layers
                )

                if not has_rescaling:

                    img = img / 255.0

                # ==================================
                # PREDICTION
                # ==================================

                result = model.predict(
                    img,
                    verbose=0
                )

                predicted_index = int(
                    np.argmax(result[0])
                )

                prediction = class_names[
                    predicted_index
                ]

                confidence = round(
                    float(
                        result[0][predicted_index] * 100
                    ),
                    2
                )

                # ==================================
                # SAVE IMAGE FOR DISPLAY
                # ==================================

                img_original = Image.open(
                    file.stream
                )

                img_original.save(filepath)

                image_path = url_for(
                    "static",
                    filename=f"uploads/{filename}"
                )

                print("Prediction:", prediction)

                print("Confidence:", confidence)

            except (
                UnidentifiedImageError,
                OSError
            ):

                error = "Invalid or corrupted image."

            except Exception as e:

                error = "Prediction failed. Please try again."

                print("Prediction Error:", str(e))

                if filename:

                    saved_file = UPLOAD_FOLDER / filename

                    if saved_file.exists():

                        saved_file.unlink()

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path,
        confidence=confidence,
        error=error
    )


# ==========================================
# 7. FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return (
        "Image is too large. Maximum allowed size is 10 MB.",
        413
    )


# ==========================================
# 8. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )