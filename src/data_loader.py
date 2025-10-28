
import os
import cv2
import numpy as np 
import pandas as pd


def load_data(train_path=r'\DeepLearning\Keras\Traffic_sign_recognition\data\Train',test_path=r'\DeepLearning\Keras\Traffic_sign_recognition\data\Test.csv',H=64,W=64):
    #train_path = 'data\Train'
    #H = 64
    #W = 64

    train_dirs = os.listdir(train_path)
    print(train_dirs)
    train_classes = {}
    train_images = []
    train_labels = []

    
    for folder in train_dirs:
        folder_path = os.path.join(train_path,folder)
        #print(folder_path)
        if not os.path.isdir(folder_path):
            continue
        folder_images = os.listdir(folder_path)
        #print(folder_images)
        images = []
        for img in folder_images:
            image = cv2.imread(os.path.join(folder_path,img))
            if image is  None:
                continue

            image = cv2.resize(image,(H,W))    
            images.append(image)

            #if len(image.shape) == 2 or image.shape[2] == 1:
                #image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

            #image = np.array(image)
            train_images.append(image)
            train_labels.append(str(folder))

        train_classes[folder] = images


        

    test_df = pd.read_csv(test_path)

    test_images_paths = test_df['Path']
    test_labels = test_df['ClassId']

    test_images = []
    for img in test_images_paths:
        image = cv2.imread(os.path.join('data',img))
        if image is None:
            continue
        image = cv2.resize(image ,(H,W))
        test_images.append(image)



    #test_images



    return train_images , train_labels ,test_images,test_labels   



if __name__ == '__main__':
    train_images , train_labels ,test_images,test_labels   =load_data()