import numpy as np
import onnxruntime as ort
from PIL import Image
from pathlib import Path

# Find the project root
project_root = Path(__file__).resolve().parents[2]

# Load the ONNX model
model_path = project_root / "4. models" / "classification" / "bird_drone_cnn.onnx"

session = ort.InferenceSession(str(model_path))

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def predict_image(image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize image
    image = image.resize((224, 224))

    # Convert image to NumPy array
    img_array = np.array(image, dtype=np.float32)

    # Normalize pixel values
    img_array = img_array / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    # Run model prediction
    prediction = session.run(
        [output_name],
        {input_name: img_array}
    )[0][0][0]

    # Convert prediction to float
    prediction = float(prediction)

    # Determine class
    if prediction >= 0.5:
        label = "drone"
    else:
        label = "bird"

    return label, prediction