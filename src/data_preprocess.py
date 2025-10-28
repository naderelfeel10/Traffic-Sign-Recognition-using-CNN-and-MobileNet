import os
import cv2
import numpy as np 
import pandas as pd
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

#import data_loader
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import src.data_loader

def augmented_images(X_train , Y_train ,data_dir=r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data', rotation_range=10,zoom_range=0.15,width_shift_range=0.1,height_shift_range=0.1,shear_range=0.15,horizontal_flip=False,fill_mode="nearest"):
    aug = ImageDataGenerator(
    rotation_range=rotation_range,
    zoom_range=zoom_range,
    width_shift_range=width_shift_range,
    height_shift_range=height_shift_range,
    shear_range=shear_range,
    horizontal_flip=horizontal_flip,
    fill_mode=fill_mode,
    )

    #X_train = np.array(X_train)
    #Y_train = np.array(Y_train)
    
    trainGen = aug.flow(X_train, Y_train, batch_size=32)
    np.save(os.path.join(data_dir,'data_aug'),trainGen)

    return trainGen
    


def preprocess_CNN(train_images,train_labels,test_images,test_labels,data_dir = r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data',num_classes=43):

    train_images , train_labels = shuffle(train_images , train_labels ,random_state=42)
    train_images = np.array(train_images)
    train_labels = np.array(train_labels)
    train_images = train_images.astype('float32') / 255.0
    # splitting 
    X_train , X_val , y_train , y_val = train_test_split(train_images,train_labels,test_size=0.2,random_state=42)

    Y_train = to_categorical(y_train, num_classes=num_classes)
    Y_val = to_categorical(y_val, num_classes=num_classes)

    test_images = np.array(test_images)
    test_images = test_images / 255.0
    Y_test = to_categorical(test_labels, num_classes=num_classes)

    np.save(os.path.join(data_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(data_dir, 'y_train.npy'), Y_train)
    np.save(os.path.join(data_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(data_dir, 'y_val.npy'), Y_val)
    np.save(os.path.join(data_dir,'X_test.npy'),test_images)
    np.save(os.path.join(data_dir,'y_test.npy'),Y_test)


    return X_train,y_train , X_val , y_val , test_images , Y_test


def MobileNetPreprocess(image,label):
    image = tf.image.resize(image, [224, 224])
    #image = image / 255.0
    return image, label

if __name__ == '__main__':
    #train_images,train_labels,test_images,test_labels = data_loader.load_data()
    #X_train,y_train , X_val , y_val , test_images , Y_test = preprocess_CNN(train_images,train_labels,test_images,test_labels)
    print("end")