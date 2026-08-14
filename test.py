import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE=(224,224)

model=tf.keras.models.load_model("best_model.keras")

test_datagen=ImageDataGenerator(rescale=1./255)

test_generator=test_datagen.flow_from_directory(
    "Dataset/Test",
    target_size=IMG_SIZE,
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

loss,accuracy=model.evaluate(test_generator)

print("Accuracy:",accuracy*100)