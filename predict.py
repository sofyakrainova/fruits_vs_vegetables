from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd
import numpy as np

TEST_DIR = "../../Python scripts/Kaggle_data/fruits_vs_vegetables/test/"
TARGET_SIZE = 150
savedModel=load_model("trained_model.keras")
print(savedModel.summary())

test_datagen = ImageDataGenerator(rescale=1/255.)

test_generator = test_datagen.flow_from_directory(TEST_DIR,
                              #classes=['test'],
                              class_mode="categorical",
                              # don't shuffle
                              shuffle=False,
                              # use same size as in training
                              target_size=(TARGET_SIZE, TARGET_SIZE),
                              batch_size= 1)


loss, accuracy = savedModel.evaluate(test_generator)
print("Accuracy:", accuracy)

preds = savedModel.predict(test_generator)
predicted_classes = preds.argmax(axis=1)
# True labels
true_classes = test_generator.classes
# Accuracy
accuracy = np.mean(predicted_classes == true_classes)
print("Test Accuracy:", accuracy)
#preds = np.array([1 if label>=0.5 else 0 for label in preds])
filenames=test_generator.filenames

results=pd.DataFrame({"id":filenames,
                      "labels":predicted_classes})
#results.to_csv("submission.csv",index=False)