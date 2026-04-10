import os
import cv2
import numpy as np
import string
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

def main():
    print("TensorFlow Version:", tf.__version__)
    
    # 1. Configuration
    DATA_DIR = "dataset/alphabet"
    IMG_SIZE = 128  # Resize images to 128x128 for faster training
    
    # Classes A to Z
    alphabets = list(string.ascii_uppercase)
    NUM_CLASSES = len(alphabets)
    
    # Helper dictionary mapping letter to index (A=0, B=1, ..., Z=25)
    label_to_index = {letter: idx for idx, letter in enumerate(alphabets)}
    
    images = []
    labels = []
    
    print("Loading alphabet dataset...")
    # 2. Extract Data
    for letter in alphabets:
        folder_path = os.path.join(DATA_DIR, letter)
        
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
                labels.append(label_to_index[letter])

    if len(images) == 0:
        print("Error: No images found. Did you run the data_collector_alphabet.py script first?")
        return
        
    print(f"Dataset successfully loaded! Total images: {len(images)}")
    
    # 3. Preprocess Data
    # Convert lists to NumPy arrays
    images = np.array(images, dtype="float32")
    labels = np.array(labels)
    
    # Normalize pixel values
    images /= 255.0
    
    # One-hot encode labels
    labels = to_categorical(labels, num_classes=NUM_CLASSES)
    
    # Split data into Training Set (80%) and Testing Set (20%)
    X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)
    
    print(f"Training on {len(X_train)} samples, Validating on {len(X_test)} samples.")
    
    # 4. Build the CNN
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        MaxPooling2D((2, 2)),
        
        # Second Convolutional Block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Third Convolutional Block
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Flatten into 1D array
        Flatten(),
        
        # Dense layers
        Dense(256, activation='relu'),
        Dropout(0.5), # Crucial for 26 classes to prevent overfitting to the training set
        
        # Output layer with 26 neurons (classes A-Z) using softmax
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    # 5. Compile the Model
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()
    
    # 6. Train the Model
    print("Starting training phase for alphabets...")
    epochs = 20 # Using 20 epochs since 26 classes require learning more complex features
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        validation_data=(X_test, y_test),
        batch_size=32
    )
    
    # 7. Evaluate and Save the Model
    test_loss, test_acc = model.evaluate(X_test,  y_test, verbose=2)
    print(f"\nTraining Complete! Final Alphabet Model Accuracy on test data: {test_acc*100:.2f}%")
    
    model_save_path = "alphabet_model.h5"
    model.save(model_save_path)
    print(f"Model saved completely to {model_save_path}")

    # Build a labels text file
    with open("labels_alphabet.txt", 'w') as f:
        for letter in alphabets:
            f.write(f"{letter}\n")
    print("Labels saved to labels_alphabet.txt")

if __name__ == "__main__":
    main()
