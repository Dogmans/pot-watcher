# Script to train and quantize for Pi Zero
import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (128, 128)
base_model = tf.keras.applications.MobileNetV2(input_shape=(128,128,3), include_top=False, alpha=0.35)
model = models.Sequential([
    layers.Rescaling(1./127.5, offset=-1, input_shape=(128,128,3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
# Note: Add model.fit() here once dataset is ready

# Save PC model (Keras format)
model.save('boil_model.keras')
print("Model boil_model.keras generated.")

# Convert to TFLite for Pi
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
with open('boil_model.tflite', 'wb') as f:
    f.write(converter.convert())
print("Model boil_model.tflite generated.")
