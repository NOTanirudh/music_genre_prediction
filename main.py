import os
import librosa
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import joblib
import soundfile as sf
from pathlib import Path
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'mp3', 'wav'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class MusicGenrePredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']
        
        
    def extract_features(self, audio_path):
        """Extract features from audio file"""
        try:
            # Load audio file
            y, sr = librosa.load(audio_path)
            
            # Extract features
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            spectral_center = librosa.feature.spectral_centroid(y=y, sr=sr)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            
            # Calculate statistics
            features = []
            features.extend(np.mean(mfccs, axis=1))
            features.extend(np.std(mfccs, axis=1))
            features.append(np.mean(spectral_center))
            features.append(np.std(spectral_center))
            features.extend(np.mean(chroma, axis=1))
            features.append(np.mean(spectral_rolloff))
            features.append(np.std(spectral_rolloff))
            
            return np.array(features)
        except Exception as e:
            print(f"Error extracting features: {str(e)}")
            return None

    def train_model(self, data_dir):
        """Train the model on a dataset of music files"""
        features_list = []
        labels = []
        
        # Process each genre folder
        for genre in self.genres:
            genre_path = os.path.join(data_dir, genre)
            if not os.path.exists(genre_path):
                continue
                
            print(f"Processing {genre}...")
            for audio_file in os.listdir(genre_path):
                if audio_file.endswith(('.mp3', '.wav')):
                    audio_path = os.path.join(genre_path, audio_file)
                    features = self.extract_features(audio_path)
                    if features is not None:
                        features_list.append(features)
                        labels.append(self.genres.index(genre))
        
        if not features_list:
            print("No features extracted. Please check your dataset.")
            return False
            
        # Convert to numpy arrays
        X = np.array(features_list)
        y = np.array(labels)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model with improved parameters
        self.model = KNeighborsClassifier(
            n_neighbors=7,  # Increased from 5 to 7 for more stable predictions
            weights='distance',
            metric='euclidean',
            algorithm='auto',  # Let sklearn choose the best algorithm
            leaf_size=30,  # Default leaf size for KDTree
            p=2  # Power parameter for Minkowski metric
        )
        self.model.fit(X_scaled, y)
        
        return True

    def predict_genre(self, audio_path):
        """Predict genre of an audio file"""
        if self.model is None:
            return "Model not trained. Please train the model first."
            
        features = self.extract_features(audio_path)
        if features is None:
            return "Error processing audio file."
            
        # Scale features
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Predict
        prediction = self.model.predict(features_scaled)[0]
        return self.genres[prediction]

# Initialize predictor
predictor = MusicGenrePredictor()

# Load or train model
if os.path.exists('knn_model.joblib') and os.path.exists('scaler.joblib'):
    print("Loading existing model...")
    predictor.model = joblib.load('knn_model.joblib')
    predictor.scaler = joblib.load('scaler.joblib')
else:
    print("Training new model...")
    data_dir = "genres_original"
    if predictor.train_model(data_dir):
        joblib.dump(predictor.model, 'knn_model.joblib')
        joblib.dump(predictor.scaler, 'scaler.joblib')
        print("Model trained and saved successfully!")
    else:
        print("Failed to train model.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            genre = predictor.predict_genre(filepath)
            os.remove(filepath)  # Clean up uploaded file
            return jsonify({'genre': genre})
        except Exception as e:
            os.remove(filepath)  # Clean up uploaded file
            return jsonify({'error': str(e)})
    
    return jsonify({'error': 'Invalid file type'})

if __name__ == "__main__":
    app.run(debug=True)
