from tensorflow import keras
from sklearn.metrics import classification_report
import numpy as np
import sys
import os
import logging

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import src.data_preprocess
import tensorflow as tf

LOG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../logs'))
os.makedirs(LOG_PATH, exist_ok=True)
LOG_FILE = os.path.join(LOG_PATH, 'evaluation.log')


logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)



logger = logging.getLogger(__name__)



sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def cnn_evaluation(x_test,y_test):
    try:
        cnn_model = keras.models.load_model(r'D:\DeepLearning\Keras\Traffic_sign_recognition\check_points\cnn_checkpoint.keras')
        loss, acc = cnn_model.evaluate(x_test, y_test, verbose=0)
        logger.info(f"CNN Test Evaluation - Loss: {loss:.4f}, Accuracy: {acc:.4f}")
        pred = cnn_model.predict(x_test)
        pred = np.argmax(pred,axis=1)
        #pred

        y_true = np.argmax(y_test, axis=1)  
        report = classification_report(y_true, pred)
        logger.info(f"\nCNN Classification Report:\n{report}")
    except Exception as e:
            logger.exception(f"Error during evaluation: {e}")
            print("An error occurred during evaluation. Check logs for details.")



def mobile_net_evaluation(test_ds):
    try:
        mobile_net_model = keras.models.load_model(r'D:\DeepLearning\Keras\Traffic_sign_recognition\check_points\mobile_net_checkpoint.keras')
        loss, acc = mobile_net_model.evaluate(test_ds)

        logger.info(f"mobile_net_model Test Evaluation - Loss: {loss:.4f}, Accuracy: {acc:.4f}")



    except Exception as e:
            logger.exception(f"Error during evaluation: {e}")
            print("An error occurred during evaluation. Check logs for details.")


if __name__ == '__main__':
    X_test = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','X_test.npy'))
    y_test = np.load(os.path.join(r'D:\DeepLearning\Keras\Traffic_sign_recognition\preprocessed_data','y_test.npy'))

    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test))

    test_ds = test_ds.map(src.data_preprocess.MobileNetPreprocess, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.batch(64).prefetch(tf.data.AUTOTUNE)

    #cnn_evaluation(X_test,y_test)
    mobile_net_evaluation(test_ds)


