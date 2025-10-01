import cv2
import matplotlib.image as mpimg
import numpy as np
import matplotlib.pyplot as plt
import random
import math
k = 5

class main:

    def __init__(self):
        image = cv2.imread("X-RAY-Hand.JPG")
        shape = image.shape
        rows, cols, channels = shape
        new_cols = cols + 20
        my_canvas = np.zeros((rows, new_cols, channels), dtype=image.dtype)
    def do_KMeans:
