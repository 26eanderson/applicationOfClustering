import cv2
import matplotlib.image as mpimg
import numpy as np
import matplotlib.pyplot as plt
import random
import math
k = 5

class main:

    def __init__(self):
        self.image = cv2.imread("X-RAY-Hand.JPG")
        self.shape = self.image.shape
        rows, cols, channels = self.shape
        self.rows, self.cols, self.channels = rows, cols, channels
        new_cols = cols + 20
        my_canvas = np.zeros((rows, new_cols, channels), dtype=image.dtype)

    def do_KMeans(self):
        data = []
        for i in range (self.rows):
            for j in range (self.cols):
                data.append(self.image[i, j])
        indices = []
        locs = []
        for i in range(k):
            index = random.randrange(len(data))
            while index in indices:
                index = random.randrange(len(data))
            indices.append(index)
            locs.append((data[index].x, data[index].y))