import cv2
import numpy as np
from tensorflow import keras
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings


class CNNHelper:
    def __init__(self, path_to_model):
        self.model = keras.models.load_model(path_to_model)

    def predict_photo(self, photo, x, y, window_size):
        photo_to_predict = photo[y:y+window_size, x:x+window_size]
        photo_to_predict = cv2.resize(photo_to_predict, (64, 64))
        photo_to_predict = np.expand_dims(photo_to_predict, axis=0)
        score = self.model.predict(np.array(photo_to_predict), verbose=0)  # Add verbose=0
        return score[0]

    def predict_photo_directly(self, photo):
        photo_to_predict = cv2.resize(photo, (64, 64))
        photo_to_predict = np.expand_dims(photo_to_predict, axis=0)
        score = self.model.predict(np.array(photo_to_predict), verbose=0)  # Add verbose=0
        return score[0]