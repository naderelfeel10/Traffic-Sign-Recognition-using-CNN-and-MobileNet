import numpy as np 
import tensorflow as tf 
import keras as keras 
import os
import pandas as pd

import cv2
from sklearn.metrics import classification_report
from keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


class CNN_model:

    def __init__(self,H=64,W=64,lr=0.001,epochs=10):
        self.H = H
        self.W = W
        self.lr = lr
        self.epochs = epochs

    def model_structure(self):
        self.model = keras.models.Sequential([    
        keras.layers.Conv2D(filters=16, kernel_size=(3,3), activation='relu', input_shape=(self.H,self.W,3)),
        keras.layers.Conv2D(filters=32, kernel_size=(3,3), activation='relu'),
        keras.layers.MaxPool2D(pool_size=(2, 2)),
        keras.layers.BatchNormalization(axis=-1),

        keras.layers.Conv2D(filters=64, kernel_size=(3,3), activation='relu'),
        keras.layers.Conv2D(filters=128, kernel_size=(3,3), activation='relu'),
        keras.layers.MaxPool2D(pool_size=(2, 2)),
        keras.layers.BatchNormalization(axis=-1),

        keras.layers.Flatten(),
        keras.layers.Dense(512, activation='relu'),
        keras.layers.BatchNormalization(),
        
        keras.layers.Dropout(rate=0.5),

        keras.layers.Dense(43, activation='softmax')
        ])

    def load_data(self):
        #self.train_Gen = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','data_aug'))
        X_train = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','X_train.npy'))
        y_train = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','y_train.npy'))
    
    
        #augmented_images(X_train, y_train)

        aug = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.15,
        horizontal_flip=False,
        fill_mode="nearest",
            )

        self.trainGen = aug.flow(X_train, y_train, batch_size=32)
        self.X_val = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','X_val.npy'))
        self.y_val = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','y_val.npy'))
           
    def model_fit(self):
        self.model_structure()
        self.load_data()
        early_stopping_cal_back = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        min_delta=0,
        patience=3,
        verbose=0,
        mode="auto",
        baseline=None,
        restore_best_weights=False,
        start_from_epoch=0,
        )

        check_point_path = r"D:\DeepLearning\Keras\Traffic_sign_recognition\check_points\cnn_checkpoint.keras"
        checkingPoint_cal_back = keras.callbacks.ModelCheckpoint(
             filepath=check_point_path,
             monitor='val_accuracy',
             mode='max',
             save_best_only=True
        )
        opt = Adam(learning_rate=self.lr, decay=self.lr / (self.epochs * 0.5))
        self.model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
        self.history = self.model.fit(self.trainGen, epochs=self.epochs, validation_data=(self.X_val, self.y_val),callbacks=[early_stopping_cal_back,checkingPoint_cal_back])




if __name__ == '__main__':
    cnn = CNN_model()
    cnn.model_fit()
    