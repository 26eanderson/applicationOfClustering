import cv2
import numpy as np
import random

class KmeansColorReduction:
    def __init__(self):
        """
        Loads the input image and sets up the canvas for displaying both the quantized image and its color palette.
        """
        # Initial presets
        self.k = 30
        self.image = "Animal.JPG"
        # Load the image and basic setup
        self.image = cv2.imread(self.image)
        self.rows, self.cols, self.channels = self.image.shape

        # Extra space on the right for the color palette
        new_cols = self.cols + 250
        self.my_canvas = np.zeros((self.rows, new_cols, self.channels), dtype=self.image.dtype)

    def do_KMeans(self, max_iters=50):
        """
        Runs K-Means clustering on the image pixels to reduce the color count.
        """
        # Flatten image data to a list of pixels
        data = np.float32(self.image.reshape((-1, 3)))

        # Randomly pick initial centroids
        centroids = self._init_centroids()

        for iteration in range(max_iters):
            print(f"iteration - {iteration}")

            # Assign each pixel to the nearest centroid
            labels = self._assign_clusters(data, centroids)

            # Recalculate centroids based on current clusters
            new_centroids = self._update_centroids(data, labels, centroids)

            # Stop if centroids don't change much
            if np.allclose(centroids, new_centroids, atol=1.0):
                print(f"Converged at iteration {iteration}")
                break

            centroids = new_centroids

        # Create the quantized image
        quantized = centroids[labels].reshape((self.rows, self.cols, 3)).astype(np.uint8)
        self.quantized_image = quantized

        # Add quantized image + palette blocks to the canvas
        self._build_canvas(quantized, centroids)

        return self.my_canvas

    def _init_centroids(self):
        """
        Creates a random set of initial centroids for K-Means.
        """
        # Generate random color centroids
        return np.array([
            [random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)]
            for _ in range(self.k)
        ], dtype=np.float32)

    def _assign_clusters(self, data, centroids):
        """
        Assigns each pixel to the nearest centroid.
        """
        # Compute distances and assign labels
        distances = np.linalg.norm(data[:, None] - centroids[None, :], axis=2)
        return np.argmin(distances, axis=1)

    def _update_centroids(self, data, labels, old_centroids):
        """
        Updates centroid positions based on current pixel assignments.
        """
        # Compute new centroids or reset empty ones randomly
        new_centroids = np.zeros_like(old_centroids)
        for i in range(self.k):
            cluster_pixels = data[labels == i]
            if len(cluster_pixels) > 0:
                new_centroids[i] = np.mean(cluster_pixels, axis=0)
            else:
                new_centroids[i] = np.array(
                    [random.randint(0, 255) for _ in range(3)], dtype=np.float32
                )
        return new_centroids

    def _build_canvas(self, quantized, centroids):
        """
        Combines the quantized image with a color palette on the right side.
        """
        # Place quantized image on the left side
        self.my_canvas[:, :self.cols] = quantized

        # Build color blocks on the right
        block_height = self.rows // self.k
        for i, color in enumerate(centroids.astype(np.uint8)):
            y1 = i * block_height
            y2 = self.rows if i == self.k - 1 else (i + 1) * block_height
            self.my_canvas[y1:y2, self.cols:] = color

    def show_result(self):
        """
        Displays the final quantized image along with the color palette.
        """
        cv2.imshow("Quantized Image with Color Palette", self.my_canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    kmeans = KmeansColorReduction()
    canvas = kmeans.do_KMeans(max_iters=50)
    kmeans.show_result()
    cv2.imwrite("Quantized_with_palette.png", canvas)