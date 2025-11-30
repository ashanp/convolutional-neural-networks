import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from PIL import Image

# --- Configuration ---
IMG_WIDTH, IMG_HEIGHT, CHANNELS = 28, 28, 1
INPUT_SHAPE = (IMG_WIDTH, IMG_HEIGHT, CHANNELS)
NUM_CLASSES = 10
BATCH_SIZE = 128
EPOCHS = 10
MODEL_FILENAME = 'mnist_cnn_model.h5'

## Part 1: Setup and Preprocessing
def load_and_preprocess_data():
    """Loads MNIST data, normalizes, and reshapes."""
    print("Loading and preprocessing MNIST data...")
    # Load the MNIST dataset
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize pixel values to the range [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # Reshape the images to include a channel dimension (28x28x1)
    # The '1' is for grayscale, RGB images would have 3
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    # Convert class labels to one-hot encoded vectors
    y_train = to_categorical(y_train, NUM_CLASSES)
    y_test = to_categorical(y_test, NUM_CLASSES)
    
    print(f"x_train shape: {x_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    return x_train, y_train, x_test, y_test

## Part 2: Model Building and Training
def build_and_train_model(x_train, y_train, x_test, y_test):
    """Defines, compiles, trains, and saves the CNN model."""
    print("\nBuilding CNN model...")
    # 
    model = Sequential([
        # 1. Convolutional Layer: Learns basic features (edges, curves)
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=INPUT_SHAPE),
        
        # 2. Pooling Layer: Reduces dimensionality and makes the model more robust to changes in position
        MaxPooling2D(pool_size=(2, 2)),
        
        # 3. Convolutional Layer: Learns more complex features
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        
        # 4. Pooling Layer
        MaxPooling2D(pool_size=(2, 2)),
        
        # 5. Dropout Layer: Prevents overfitting by randomly setting a fraction of input units to 0
        Dropout(0.25),
        
        # 6. Flatten Layer: Converts the 2D feature maps into a 1D vector for the Dense layers
        Flatten(),
        
        # 7. Dense (Fully-Connected) Layer: Processes the features for classification
        Dense(128, activation='relu'),
        
        # 8. Dropout Layer
        Dropout(0.5),
        
        # 9. Output Layer: 10 neurons (one for each digit 0-9) with softmax for probability distribution
        Dense(NUM_CLASSES, activation='softmax')
    ])

    print("Compiling model...")
    model.compile(
        loss='categorical_crossentropy', # Appropriate loss for multi-class classification
        optimizer='adam',                # Efficient optimization algorithm
        metrics=['accuracy']
    )
    
    model.summary()

    print("\nTraining model...")
    # Train the model
    model.fit(
        x_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(x_test, y_test),
        verbose=1
    )

    # Evaluate the model on the test set
    score = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest loss: {score[0]:.4f}")
    print(f"Test accuracy: {score[1]:.4f}")

    # Save the trained model
    model.save(MODEL_FILENAME)
    print(f"\nModel saved as {MODEL_FILENAME}")
    return model

## Part 3: Prediction on Custom Images
def preprocess_custom_image(image_path):
    """Loads a custom image, resizes, converts to grayscale, normalizes, and reshapes."""
    try:
        # Load image and convert to grayscale
        img = Image.open(image_path).convert('L')
        # Resize to 28x28 (MNIST standard size)
        img = img.resize((IMG_WIDTH, IMG_HEIGHT))
        
        # Convert to numpy array
        img_array = np.array(img).astype('float32')
        
        # Invert colors if necessary (MNIST is white digit on black background)
        # Assuming your image might be black digit on white background, which is common
        # We invert it so the digit is brighter (closer to 255)
        # If the background is already black, this line can be removed or modified.
        img_array = 255.0 - img_array
        
        # Normalize to [0, 1]
        img_array /= 255.0
        
        # Reshape to (1, 28, 28, 1) for the model: 1 image, 28x28 pixels, 1 channel
        img_input = np.expand_dims(img_array, axis=0)
        img_input = np.expand_dims(img_input, axis=-1)
        
        return img_input
        
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return None
    except Exception as e:
        print(f"An error occurred during image processing: {e}")
        return None

def predict_custom_image(model_filename, image_path):
    """Loads the model and predicts the digit in a custom image."""
    try:
        # Load the trained model
        model = load_model(model_filename)
        print(f"\nModel loaded from {model_filename}.")
        
        # Preprocess the custom image
        processed_img = preprocess_custom_image(image_path)
        
        if processed_img is not None:
            # Make the prediction
            predictions = model.predict(processed_img, verbose=0)
            
            # The prediction is a probability vector, get the class with the highest probability
            predicted_digit = np.argmax(predictions[0])
            confidence = np.max(predictions[0]) * 100
            
            print(f"Image Path: {image_path}")
            print(f"Prediction Probabilities: {predictions[0]}")
            print(f"Predicted Digit: **{predicted_digit}** with **{confidence:.2f}%** confidence.")
            
    except Exception as e:
        print(f"An error occurred during prediction: {e}")

# --- Main Execution Block ---
if __name__ == "__main__":
    # 1. Load and train the model (Only run this once)
    # x_train, y_train, x_test, y_test = load_and_preprocess_data()
    
    # You can comment out this line after the first run and if you have the saved model file
    #cnn_model = build_and_train_model(x_train, y_train, x_test, y_test)
    
    # 2. Use the trained model for your custom images
    # NOTE: Replace 'path/to/your/image.png' with the actual path to your image file.
    # The image should ideally be a single digit, isolated, and grayscale for best results.
    # Create a small sample image named 'my_test_digit.png' if you don't have one to test.
    custom_image_path = 'image_5.png' 
 
    # --- Example of a simple placeholder image creation for testing ---
    # This creates a dummy black image for demonstration. You must replace it with a real digit image.
    try:
        # Check if the model file exists, if not, create a dummy image to prompt user to replace it
        if not tf.io.gfile.exists(custom_image_path):
             dummy_image = Image.new('L', (28, 28), color = 0)
             dummy_image.save(custom_image_path)
             print(f"\nPlaceholder image '{custom_image_path}' created. **PLEASE REPLACE THIS WITH A REAL IMAGE OF A HANDWRITTEN DIGIT (0-9).**")
    except Exception as e:
        print(f"Could not create dummy image: {e}")
        
    predict_custom_image(MODEL_FILENAME, custom_image_path)
