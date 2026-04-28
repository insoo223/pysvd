import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color

# Step 1: Load a grayscale image
img = io.imread('Lenna.png')
gray = color.rgb2gray(img)

# Step 2: Compute SVD
U, S, Vt = np.linalg.svd(gray, full_matrices=False)

# Step 3: Function to reconstruct image using top k singular values
def reconstruct_image(k):
    return np.dot(U[:, :k], np.dot(np.diag(S[:k]), Vt[:k, :]))

# Step 4: Display results for different k values
fig, axes = plt.subplots(1, 4, figsize=(12, 4))
k_values = [5, 20, 100, len(S)]

for i, k in enumerate(k_values):
    compressed = reconstruct_image(k)
    axes[i].imshow(compressed, cmap='gray')
    axes[i].set_title(f'{k} Singular Values')
    axes[i].axis('off')

plt.tight_layout()
plt.show()
