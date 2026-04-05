import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    image_size=(128, 128),
    batch_size=32
)

class_names = dataset.class_names
print("Classes:", class_names)

dataset = dataset.map(lambda x, y: (x/255.0, y))

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(dataset, epochs=10)

model.save("model.h5")

plt.plot(history.history['accuracy'])
plt.title("Model Accuracy")
plt.show()

print("Training Completed & Model Saved")
