import shutil
import random
import numpy as np
import os
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array

base_dir = "../../Python scripts/Kaggle_data/fruits_vs_vegetables/train/"
folder_names = [
        name
        for name in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, name))
    ]
print(folder_names)
print("Number of classes", len(folder_names))
apples_dir = os.path.join(base_dir, folder_names[0] + "/")
#cats_dir = os.path.join(base_dir, "cats/")

# Print sample images
plt.imshow(load_img(f"{os.path.join(apples_dir, os.listdir(apples_dir)[0])}"))
plt.show()
plt.imshow(load_img(f"{os.path.join(apples_dir, os.listdir(apples_dir)[1])}"))
plt.show()

# check images shape and maximum value for pixels
sample_image  = load_img(f"{os.path.join(apples_dir, os.listdir(apples_dir)[0])}")
# Convert the image into its numpy array representation
sample_array = img_to_array(sample_image)
print(f"Each image has shape: {sample_array.shape}")
print(f"The maximum pixel value used is: {np.max(sample_array)}")