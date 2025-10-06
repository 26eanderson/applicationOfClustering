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
        self.my_canvas = np.zeros((rows, new_cols, channels), dtype=image.dtype)

    def do_KMeans(self, max_iters=50):
        data = self.image.reshape((-1, 3))
        data = np.float32(data)

        centroids = np.array([
            [random.randint(0, 255),
             random.randint(0, 255),
             random.randint(0, 255)] for _ in range(k)
        ], dtype=np.float32)

        for iteration in range(max_iters):
            # Assign each pixel to the nearest centroid
            distances = np.linalg.norm(data[:, None] - centroids[None, :], axis=2)
            labels = np.argmin(distances, axis=1)

            # Compute new centroids (mean color of assigned pixels)
            new_centroids = np.zeros_like(centroids)
            for i in range(k):
                cluster_pixels = data[labels == i]
                if len(cluster_pixels) > 0:
                    new_centroids[i] = np.mean(cluster_pixels, axis=0)
                else:
                    # reinitialize empty cluster
                    new_centroids[i] = np.array([random.randint(0, 255) for _ in range(3)], dtype=np.float32)

            # Check for convergence (centroids stop moving)
            if np.allclose(centroids, new_centroids, atol=1.0):
                print(f"Converged at iteration {iteration}")
                break
            centroids = new_centroids

        # --- Step 3: Replace each pixel color with its centroid ---
        quantized = centroids[labels].reshape((self.rows, self.cols, 3))
        quantized = np.uint8(quantized)

        self.centroids = centroids
        self.my_canvas[:, :self.cols] = quantized

        block_height = self.rows // self.k
        for i, color in enumerate(centroids.astype(np.uint8)):
            y1 = i * block_height
            y2 = (i + 1) * block_height if i < k - 1 else self.rows
            self.my_canvas[y1:y2, self.cols:] = color  # solid color block

        self.centroids = centroids
        self.quantized_image = quantized

        return self.my_canvas

    def show_result(self):
        """
        Displays the final image (quantized image + color palette strip).
        """
        cv2.imshow("Quantized Image with Color Palette", self.my_canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    kmeans = main()
    canvas = kmeans.do_KMeans(max_iters=20)
    kmeans.show_result()
    cv2.imwrite("Quantized_with_palette.png", canvas)
