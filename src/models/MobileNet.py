import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, Activation, Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.optimizers import Adam
import cv2
from tensorflow.keras.metrics import categorical_crossentropy
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import os
import random
import shutil

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import src.data_preprocess

class MobileNet_model:
    def __inti__(self,lr=.001):
        self.lr  = lr

    def load_data(self):
        self.X_train = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','X_train.npy'))
        self.y_train = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','y_train.npy'))
        self.X_val = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','X_val.npy'))
        self.y_val = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','y_val.npy'))

    def data_preprocess(self):
        self.load_data()
        self.train_ds = tf.data.Dataset.from_tensor_slices((self.X_train, self.y_train))
        self.train_ds = self.train_ds.map(src.data_preprocess.MobileNetPreprocess, num_parallel_calls=tf.data.AUTOTUNE)
        self.train_ds = self.train_ds.batch(64).prefetch(tf.data.AUTOTUNE)

        self.val_ds = tf.data.Dataset.from_tensor_slices((self.X_val, self.y_val))
        self.val_ds = self.val_ds.map(src.data_preprocess.MobileNetPreprocess, num_parallel_calls=tf.data.AUTOTUNE)
        self.val_ds = self.val_ds.batch(64).prefetch(tf.data.AUTOTUNE)

    def loading_model(self):
        self.mobile = tf.keras.applications.mobilenet.MobileNet()
    
    def model_structure(self):
        self.loading_model()
        cutted_x = self.mobile.layers[-6].output
        x = tf.keras.layers.GlobalAveragePooling2D()(cutted_x)
        output = Dense(units=43,activation='softmax')(x)
        self.model = Model(inputs=self.mobile.input , outputs=output)
        for l in self.model.layers[:-23]:
            l.trainable = False

    def fit_mobilNet(self):
        self.data_preprocess()
        self.model_structure()
        self.model.compile(optimizer=Adam(learning_rate=0.001) , loss='categorical_crossentropy',metrics=['accuracy'])

        early_stopping_cal_back = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=0,
            patience=3,
            verbose=1,
            mode="auto",
            baseline=None,
            restore_best_weights=True,  # Recommended: restores best model after early stop
            start_from_epoch=0,
        )

        check_point_path = r"D:\DeepLearning\Keras\Traffic_sign_recognition\check_points\mobile_net_checkpoint.keras"
        checkingPoint_cal_back = keras.callbacks.ModelCheckpoint(
            filepath=check_point_path,
            monitor='val_accuracy',
            mode='max',
            save_best_only=True,
            verbose=1
        )

        history = self.model.fit(
        self.train_ds,
        epochs=10,
        validation_data=self.val_ds,
        callbacks=[early_stopping_cal_back, checkingPoint_cal_back]
        )

if __name__ == '__main__':
    mobile_net = MobileNet_model()
    mobile_net.fit_mobilNet()