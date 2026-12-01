from PIL import Image
from predict_cnn import predict_image

image_path = input("Enter image path: ").strip('"')
image = Image.open(image_path)

label, probability = predict_image(image)
if label == "drone":
    confidence = probability
else:
    confidence = 1 - probability

print("\nPrediction: ",label.upper())
print("Confidence: ", f"{confidence:.2%}")
print("Raw sigmoid output: ", f"{probability:.4f}")