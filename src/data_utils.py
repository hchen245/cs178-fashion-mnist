from tensorflow.keras.datasets import fashion_mnist
import numpy as np
from sklearn.model_selection import train_test_split

def preprocess() -> list:
    """
    preprocess the data and return the needed arrays
    :return: a list of the arrays needed in the order of training images, training labels,
     validation images, validation labels,
      and test images and test labels
    """
    (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

    converted_X_train = X_train.astype(np.float32) / 255
    converted_X_test = X_test.astype(np.float32) / 255

    train_images, val_images, train_labels, val_labels = train_test_split(converted_X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)


    return [train_images, train_labels, val_images, val_labels, converted_X_test, y_test]
