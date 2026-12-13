# Handwritten Digit Recognition using ANN
# MNIST Handwritten Digit Recognizer using ANN

 **Live Demo:** [Try the MNIST Digit Recognizer](https://mnist-ann-digit-recognizer-ammqtpnqu98cqnvursl7za.streamlit.app/)

An interactive handwritten digit recognition application built using an Artificial Neural Network (ANN), TensorFlow, and Streamlit.

Draw any digit from 0–9 and let the trained neural network predict it!



## Project Overview
This project is a Handwritten Digit Recognition System built using an Artificial Neural Network (ANN).

It uses the MNIST dataset to recognize handwritten digits from 0 to 9. Users can draw a digit on an interactive web application and receive a prediction from the trained model.

## Technologies Used
- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Streamlit
- Pillow

## Project Features
- MNIST dataset loading and preprocessing
- ANN model development using Dense layers
- Model training and evaluation
- Training and validation accuracy visualization
- Interactive digit drawing canvas
- Digit prediction with confidence score

## Project Structure
- `main.py` – Data preprocessing, ANN model training and evaluation.
- `app.py` – Interactive Streamlit application.
- `mnist_ann.keras` – Saved trained ANN model.
- `requirements.txt` – Project dependencies.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Learning Outcome
This project helped me gain practical experience with Artificial Neural Networks, image preprocessing, model training, evaluation and deployment preparation.
