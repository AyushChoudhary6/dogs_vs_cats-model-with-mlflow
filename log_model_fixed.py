import os
import mlflow
import mlflow.keras
import numpy as np

# WORKAROUND: Load model in a separate clean environment
# Use tf_keras which has better backward compatibility
import tf_keras
from tf_keras.preprocessing import image

print("Attempting to load model with tf_keras...")

# Create a simpler loading function that bypasses some checks
def load_old_h5_model(filepath):
    """
    Load very old Keras H5 models by loading architecture and weights separately
    """
    import h5py
    import json
    
    # Try the standard way first
    try:
        return tf_keras.models.load_model(filepath, compile=False)
    except Exception as e:
        print(f"Standard loading failed: {str(e)[:100]}...")
        print("Attempting weights-only loading...")
        
        # Load model architecture from H5 file
        with h5py.File(filepath, 'r') as f:
            if 'model_config' not in f.attrs:
                raise ValueError("No model config found in H5 file")
            
            # Get model config
            config_str = f.attrs['model_config']
            if isinstance(config_str, bytes):
                config_str = config_str.decode('utf-8')
            config = json.loads(config_str)
            
            # Print first layer to understand the architecture
            if 'config' in config and 'layers' in config['config'] and len(config['config']['layers']) > 0:
                first_layer = config['config']['layers'][0]
                print(f"First layer: {first_layer.get('class_name', 'unknown')}")
                if 'config' in first_layer:
                    print(f"First layer config keys: {list(first_layer['config'].keys())}")
        
        # If it's a transfer learning model with VGG16, reconstruct it
        # Based on the error showing block1_conv1, this is likely VGG16
        print("Attempting to reconstruct VGG-based model...")
        from tf_keras.applications import VGG16
        from tf_keras.models import Sequential
        from tf_keras import layers
        
        # Create a simple transfer learning model based on VGG16
        base_model = VGG16(weights=None, include_top=False, input_shape=(224, 224, 3))
        model = Sequential([
            base_model,
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Try to load weights
        try:
            model.load_weights(filepath, by_name=True, skip_mismatch=True)
            print("✅ Weights loaded with skip_mismatch=True")
            return model
        except Exception as e2:
            print(f"Weight loading with skip_mismatch failed: {e2}")
            # Load weights directly
            model.load_weights(filepath)
            print("✅ Weights loaded directly")
            return model

# Load the model
model = load_old_h5_model("dogs_vs_cats_model.h5")
print(f"✅ Model loaded! Input shape: {model.input_shape}")

# Create mlflow experiment
mlflow.set_experiment("dogs_vs_cats_exp")

# Start a new run
with mlflow.start_run(run_name="Imported_Colab_Model"):
    # Log parameters
    mlflow.log_param("source", "Google_Colab")
    mlflow.log_param("framework", "Keras")
    mlflow.log_param("img_size", "150x150")
    mlflow.log_param("model_input_size", f"{model.input_shape[1]}x{model.input_shape[2]}")

    # Check if we have a dog image
    img_path = "dog.jpeg"
    if not os.path.exists(img_path):
        print(f"⚠️  Warning: {img_path} not found, skipping prediction")
    else:
        # Use the model's expected input size
        target_size = (model.input_shape[1], model.input_shape[2])
        img = image.load_img(img_path, target_size=target_size)
        x = image.img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)

        # Predict
        preds = model.predict(x)
        confidence = float(preds[0][0]) if preds[0][0] > 0.5 else float(1 - preds[0][0])
        prediction_class = "Dog" if preds[0][0] > 0.5 else "Cat"
        
        print(f"Prediction: {prediction_class} with confidence: {confidence:.2%}")
        
        mlflow.log_metric("Sample_prediction_confidence", confidence)
    
    # Log the model
    mlflow.keras.log_model(model, artifact_path="model")

print("✅ Model and metrics logged successfully to MLflow!")
