# Sign Language Detection (ASL)

A real-time American Sign Language (ASL) alphabet detection application. This project uses a custom-trained Convolutional Neural Network (CNN) built with TensorFlow/Keras and uses OpenCV for real-time webcam video processing.

## 🚀 Features
* **Live Webcam Detection**: Reads real-time video feed to detect hand gestures.
* **Smart Bounding Box**: Uses background subtraction and contour detection to dynamically crop the user's hand, ensuring the model inference aligns perfectly with the training data.
* **High Accuracy CNN**: Trained on the Sign Language MNIST dataset (24 classes: A-Z, excluding J and Z which require motion).

## 🛠️ Technology Stack
* Python 3
* OpenCV (cv2)
* TensorFlow & Keras
* Pandas & NumPy
* Scikit-Learn

## 📂 Project Structure
* `train_mnist.py`: A script that automatically downloads the Sign Language MNIST dataset from a remote source, preprocesses it, trains the CNN model from scratch, and saves the weights.
* `model_for_gesture.py`: The main application script. It opens your webcam, isolates your hand using a background subtraction algorithm, and feeds the dynamically cropped image to the trained model for real-time prediction.
* `DataFlair_trainCNN.py` & `create_gesture_data.py`: Legacy/alternative scripts for manually capturing gesture datasets and training.

## ⚙️ How to Run

### 1. Install Dependencies
Ensure you have the required Python libraries installed:
```bash
pip install tensorflow opencv-python numpy pandas scikit-learn
```

### 2. Train the Model
Before running the webcam application, you must train the model so it can generate the `best_model_dataflair3.h5` weights file.
```bash
python train_mnist.py
```
*(This will download the required dataset, train the neural network for 5 epochs, and save the model locally.)*

### 3. Run the Real-Time Detection
Once training is complete, start the webcam application:
```bash
python model_for_gesture.py
```

**Instructions for the Webcam App:**
1. Wait a few seconds when the app opens for the camera to capture the static background.
2. Place your hand inside the colored bounding box (Region of Interest).
3. Form ASL alphabet gestures with your hand. The prediction will appear on the screen!
4. Press `Esc` to close the application.
