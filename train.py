import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout
)

# Load Training and Validation Dataset

train_data, val_data = tf.keras.utils.image_dataset_from_directory(
    'train',
    image_size=(128, 128),
    batch_size=32,
    validation_split=0.2,
    subset='both',
    seed=123,
    color_mode='grayscale'
)

# Load Testing Dataset

test_data = tf.keras.utils.image_dataset_from_directory(
    'test',
    image_size=(128, 128),
    batch_size=32,
    shuffle=False,
    color_mode='grayscale'
)

# Print Dataset Information

print(train_data)
print(val_data)
print(test_data)

# Normalize Images

def preprocess(image, label):

    # Normalize pixel values from 0-255 to 0-1
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


# Apply Preprocessing

train_data = train_data.map(preprocess)
val_data = val_data.map(preprocess)
test_data = test_data.map(preprocess)


# Optimize Dataset Performance

AUTOTUNE = tf.data.AUTOTUNE

train_data = train_data.prefetch(buffer_size=AUTOTUNE)
val_data = val_data.prefetch(buffer_size=AUTOTUNE)
test_data = test_data.prefetch(buffer_size=AUTOTUNE)


# Build CNN Model

model = Sequential([

    tf.keras.layers.Input(shape=(128, 128, 1)),

    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(64, activation='relu'),

    Dropout(0.5),

    Dense(5, activation='softmax')

])


# Compile Model

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# Model Summary

model.summary()


# Train Model

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20
)


# Evaluate Testing Dataset

test_loss, test_accuracy = model.evaluate(test_data)

print("\nTest Loss:", test_loss)

print("Test Accuracy:", test_accuracy * 100, "%")


# Save Model

model.save('sea_creature_cnn.keras')

print("\n\n----- Sea creature Model Saved Successfully!! -----")