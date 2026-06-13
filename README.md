# Image Recognition Using MobileNetV2

## Project Overview
This project is a simple AI-based Image Recognition system built using TensorFlow and a pre-trained MobileNetV2 model.  
It detects objects in an image and predicts the most likely labels with confidence scores.

## How It Works
- Loads a pre-trained MobileNetV2 model trained on ImageNet dataset
- Accepts an input image
- Preprocesses the image for the model
- Predicts top 3 possible objects
- Displays labels with confidence scores

## Technologies Used
- Python
- TensorFlow
- Keras
- NumPy
- Pillow (PIL)

## Project Structure
Image-Recognition/
├── image_recognition.py
├── sample.png
└── README.md

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Run the script:
   python image_recognition.py

## Example Output
golden_retriever --> 90.81%  
Labrador_retriever --> 2.17%  
kuvasz --> 0.73%

## Learning Outcome
- Understanding pre-trained deep learning models
- Image preprocessing techniques
- AI-based classification workflow

## Author
AYESHA WARIS
