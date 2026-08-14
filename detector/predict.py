import tensorflow as tf
import numpy as np
import cv2
import os

MODEL_PATH = "best_model.keras"
IMG_SIZE = 224

model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(image_path)

    image = cv2.imread(image_path)

    if image is None:
        raise Exception("Unable to read image")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)[0][0]

    if prediction >= 0.5:
        return "REAL", float(prediction * 100)

    return "FAKE", float((1 - prediction) * 100)