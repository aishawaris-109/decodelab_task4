# Image Recognition Using MobileNetV2

import numpy as np

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.preprocessing import image

# Load pre-trained MobileNetV2 model
print("Loading MobileNetV2 model...")
model = MobileNetV2(weights='imagenet')
print("Model loaded successfully!\n")

# Load image
img_path = "sample.png"

# Resize image to 224x224 pixels
img = image.load_img(img_path, target_size=(224, 224))

print("Image loaded successfully!")

# Convert image into numerical array
img_array = image.img_to_array(img)

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Preprocess image for MobileNetV2
img_array = preprocess_input(img_array)

# Make prediction
print("\nAnalyzing image...")
predictions = model.predict(img_array)

# Get top 3 predictions
results = decode_predictions(predictions, top=3)[0]

# Display results
print("\nRecognition Results:\n")

for i, (_, label, confidence) in enumerate(results, start=1):
    print(f"{i}. {label} --> {confidence * 100:.2f}% confidence")

print("\nRecognition completed successfully!")