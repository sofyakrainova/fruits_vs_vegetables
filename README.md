# fruits_vs_vegetables
image multilabels classification project  
Data is taken from here: https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition. The idea is to utilize model from binary image recognition, from cat_vs_dogs project  
=============================== Baseline Model ==================  
For CNN with next configuration:  
model = tf.keras.models.Sequential([  
    tf.keras.layers.Conv2D(26, (3,3), activation='relu', input_shape=(TARGET_SIZE, TARGET_SIZE, 3)),  
    tf.keras.layers.MaxPooling2D(2,2),  
    tf.keras.layers.Conv2D(16, (3,3), activation='relu'),  
    tf.keras.layers.MaxPooling2D(2,2),  
    tf.keras.layers.Conv2D(36, (2,2), activation='relu'),  
    tf.keras.layers.MaxPooling2D(2,2),  
    tf.keras.layers.Flatten(),  
    tf.keras.layers.Dropout(0.2),  
    tf.keras.layers.Dense(416, activation='relu'),  
    tf.keras.layers.Dense(36, activation='softmax')  
])  
Train accuracy: 0.989  
Validation accuracy: 0.960  
Test accuracy: 0.961  
