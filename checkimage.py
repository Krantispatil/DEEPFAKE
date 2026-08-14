import tensorflow as tf
import numpy as np
import cv2
import os

# -------------------------------
# Load Model
# -------------------------------
MODEL_PATH = "best_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = 224

# -------------------------------
# Predict Function
# -------------------------------
def predict_image(image_path):

    if not os.path.exists(image_path):
        print("Image not found.")
        return

    image = cv2.imread(image_path)

    if image is None:
        print("Unable to read image.")
        return

    original = image.copy()

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    image = image.astype("float32") / 255.0

    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)[0][0]

    if prediction >= 0.5:
        label = "REAL"
        confidence = prediction
    else:
        label = "FAKE"
        confidence = 1 - prediction

    print("-------------------------------------")
    print("Prediction :", label)
    print("Confidence :", round(confidence * 100, 2), "%")
    print("-------------------------------------")

    cv2.putText(
        original,
        f"{label} ({confidence*100:.2f}%)",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0) if label=="REAL" else (0,0,255),
        2
    )

    cv2.imshow("Prediction", original)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# -------------------------------
# Main
# -------------------------------

if __name__ == "__main__":

    image_path = input("Enter Image Path : ")

    predict_image(image_path)