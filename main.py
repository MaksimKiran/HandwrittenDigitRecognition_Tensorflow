import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf

try:
    model = tf.keras.models.load_model('HandWrittenDigitRecognition_Tensorflow.keras')
    mnist = tf.keras.datasets.mnist
    _, (test_x, test_y) = mnist.load_data()
    test_x = tf.keras.utils.normalize(test_x, axis=1)
    loss, accuracy = model.evaluate(test_x, test_y)
    print(loss)
    print(accuracy)
except:
    mnist = tf.keras.datasets.mnist
    (train_x, train_y), (test_x, test_y) = mnist.load_data()

    train_x = tf.keras.utils.normalize(train_x, axis=1)
    test_x = tf.keras.utils.normalize(test_x, axis=1)

    model = tf.keras.models.Sequential()
    model.add(tf.keras.layers.Flatten(input_shape=(28, 28)))
    model.add(tf.keras.layers.Dense(128, activation="relu"))
    model.add(tf.keras.layers.Dense(128, activation="relu"))
    model.add(tf.keras.layers.Dense(10, activation="softmax"))

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    model.fit(train_x, train_y, epochs=3)

    model.save('HandWrittenDigitRecognition_Tensorflow.keras')

