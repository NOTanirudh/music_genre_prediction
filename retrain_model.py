import os
import joblib
from main import MusicGenrePredictor

def retrain_model():
    # Delete existing model files
    model_files = ['knn_model.joblib', 'scaler.joblib', 'model.joblib']
    for file in model_files:
        if os.path.exists(file):
            os.remove(file)
            print(f"Removed existing model file: {file}")

    # Initialize predictor
    predictor = MusicGenrePredictor()
    
    # Train new model
    print("Starting model training...")
    data_dir = "genres_original"
    
    if predictor.train_model(data_dir):
        # Save the new model
        joblib.dump(predictor.model, 'knn_model.joblib')
        joblib.dump(predictor.scaler, 'scaler.joblib')
        print("Model trained and saved successfully!")
        
        # Print model parameters
        print("\nModel Parameters:")
        print(f"Number of neighbors: {predictor.model.n_neighbors}")
        print(f"Weights: {predictor.model.weights}")
        print(f"Metric: {predictor.model.metric}")
        print(f"Number of features: {predictor.model.n_features_in_}")
        print(f"Number of classes: {len(predictor.genres)}")
    else:
        print("Failed to train model. Please check your dataset.")

if __name__ == "__main__":
    retrain_model() 