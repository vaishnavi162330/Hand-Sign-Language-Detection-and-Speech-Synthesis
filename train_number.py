import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

def main():
    print("TensorFlow Version:", tf.__version__)
    
    # 1. Configuration
    DATA_DIR = "dataset/number"
    IMG_SIZE = 128  # Resize images to 128x128 for faster training
    NUM_CLASSES = 10 # Numbers 0 to 9
    
    images = []
    labels = []
    
    print("Loading dataset...")
    # 2. Extract Data
    for label in range(NUM_CLASSES):
        folder_path = os.path.join(DATA_DIR, str(label))
        
        # Check if the folder exists
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} doesn't exist.")
            continue
            
        for file_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, file_name)
            
            # Read and process image
            img = cv2.imread(img_path)
            if img is not None:
                # Resize the image to make training faster
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(label)

    if len(images) == 0:
        print("Error: No images found. Did you run the data_collection.py script first?")
        return
        
    print(f"Dataset successfully loaded! Total images: {len(images)}")
    
    # 3. Preprocess Data
    # Convert lists to NumPy arrays
    images = np.array(images, dtype="float32")
    labels = np.array(labels)
    
    # Normalize pixel values to be between 0 and 1
    images /= 255.0
    
    # One-hot encode labels (e.g., label '3' becomes [0,0,0,1,0,0,0,0,0,0])
    labels = to_categorical(labels, num_classes=NUM_CLASSES)
    
    # Split data into Training Set (80%) and Testing Set (20%)
    X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)
    
    print(f"Training on {len(X_train)} samples, Validating on {len(X_test)} samples.")
    
    # 4. Build the Convolutional Neural Network (CNN)
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D((2, 2)),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Third Convolutional Block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Flatten into 1D array for fully connected layers
        Flatten(),
        
        # Dense layers for decision making
        Dense(128, activation='relu'),
        Dropout(0.5), # Prevent overfitting to our small dataset
        
        # Output layer with 10 neurons (classes 0-9) using softmax
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # 5. Compile the Model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    # Display the model architecture
    model.summary()
    
    # 6. Train the Model!
    print("Starting training phase...")
    epochs = 15 # 15 iterations over the dataset is usually enough for a simple dataset
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        validation_data=(X_test, y_test),
        batch_size=32 # Train in batches of 32 images
    )
    
    # 7. Evaluate and Save the Model
    test_loss, test_acc = model.evaluate(X_test,  y_test, verbose=2)
    print(f"\nTraining Complete! Final Model Accuracy on test data: {test_acc*100:.2f}%")
    
    model_save_path = "number_model.h5"
    model.save(model_save_path)
    print(f"Model saved completely to {model_save_path}")

    # Optionally build a labels txt for the detector
    with open("labels.txt", 'w') as f:
        for i in range(10):
            f.write(f"{i}\n")
    print("Labels saved to labels.txt")

if __name__ == "__main__":
    main()
