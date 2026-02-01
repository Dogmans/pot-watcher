# Auto-detect runtime (PC vs Pi) and run correct model
import platform
import cv2
import numpy as np

IMG_SIZE = (128, 128)


def is_arm() -> bool:
    machine = platform.machine().lower()
    return "arm" in machine or "aarch64" in machine


if is_arm():
    # Raspberry Pi / ARM -> TFLite runtime
    from tflite_runtime.interpreter import Interpreter

    interpreter = Interpreter(model_path="boil_model.tflite")
    interpreter.allocate_tensors()
    input_idx = interpreter.get_input_details()[0]["index"]
    output_idx = interpreter.get_output_details()[0]["index"]

    def predict(frame: np.ndarray) -> float:
        img = cv2.resize(frame, IMG_SIZE).astype(np.float32)
        interpreter.set_tensor(input_idx, np.expand_dims(img, axis=0))
        interpreter.invoke()
        return float(interpreter.get_tensor(output_idx)[0][0])

else:
    # PC -> TensorFlow / Keras
    import tensorflow as tf

    model = tf.keras.models.load_model("boil_model.keras")

    def predict(frame: np.ndarray) -> float:
        img = cv2.resize(frame, IMG_SIZE).astype(np.float32)
        pred = model.predict(np.expand_dims(img, axis=0), verbose=0)
        return float(pred[0][0])


cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    score = predict(frame)
    print("BOILING" if score > 0.5 else "Safe")
