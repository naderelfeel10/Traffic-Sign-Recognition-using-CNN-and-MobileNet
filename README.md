# Traffic Sign Recognition

## Overview
This project focuses on **Traffic Sign Recognition (TSR)** using deep learning techniques. The goal is to classify traffic signs from images into 43 different classes using both a **custom CNN model** and a **pre-trained MobileNet model**.  

The project includes:
- Image preprocessing (resizing, normalization)
- Data augmentation to improve performance
- Model training and evaluation
- Comparison between a custom CNN and a pre-trained MobileNet

## Dataset
The dataset used is **GTSRB (German Traffic Sign Recognition Benchmark)**, available on [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign).

- **Number of classes:** 43
- **Images:** Colored, varying sizes
- **Recommended preprocessing:** Resize to 64x64 pixels, normalize pixel values


## Dependencies
- Python 3.9+
- TensorFlow 2.x
- Keras
- OpenCV (`cv2`)
- NumPy
- pandas
- scikit-learn
- matplotlib

Install required packages using pip:

bash
pip install tensorflow keras opencv-python numpy pandas scikit-learn matplotlib
Usage
1. Custom CNN Model
python
Copy code
from cnn_model import CNN_model

cnn = CNN_model(H=64, W=64, lr=0.001, epochs=10)
cnn.model_fit()
Uses data augmentation via ImageDataGenerator

Saves the best model checkpoint at check_points/cnn_checkpoint.keras

Monitors val_loss for early stopping

2. Pre-trained MobileNet Model
python
Copy code
from mobilenet_model import MobileNet_model

mobile_net = MobileNet_model(lr=0.001)
mobile_net.fit_mobilNet()
Fine-tunes MobileNet for 43 traffic sign classes

Applies custom preprocessing function

Saves best checkpoint at check_points/mobile_net_checkpoint.keras

Uses early stopping with restoration of best weights

Data Preprocessing
Resize all images to 64x64 pixels

Normalize pixel values to range [0, 1]

Apply data augmentation (rotation, zoom, shifts, shear) for CNN

For MobileNet: use MobileNetPreprocess function from src.data_preprocess

Model Evaluation
Accuracy and loss during training

Confusion matrix to visualize performance across classes

Comparison between custom CNN and MobileNet

Example of generating a confusion matrix:

python
Copy code
from sklearn.metrics import confusion_matrix
import numpy as np

y_pred = np.argmax(model.predict(X_val), axis=1)
y_true = np.argmax(y_val, axis=1)
cm = confusion_matrix(y_true, y_pred)
print(cm)
Bonus
Data augmentation improved CNN performance significantly

Fine-tuned MobileNet generally achieves higher accuracy than the custom CNN due to transfer learning
