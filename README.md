# Music Genre Predictor

This project uses machine learning to predict the genre of a music file. It extracts various audio features using librosa and uses a Random Forest Classifier to predict the genre.

## Features

- Supports multiple music genres (blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock)
- Extracts various audio features including MFCCs, spectral features, and chroma features
- Uses Random Forest Classifier for genre prediction
- Saves trained model for future use

## Setup

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Prepare your dataset:
   - Create a directory structure where each genre has its own folder
   - Place audio files (.mp3 or .wav) in their respective genre folders
   - Update the `data_dir` path in `main.py` to point to your dataset directory

## Usage

1. Run the script:
```bash
python main.py
```

2. The program will:
   - Load an existing trained model if available
   - If no model exists, it will train a new model using your dataset
   - Provide an interactive menu to predict genres from audio files

3. To predict a genre:
   - Choose option 1 from the menu
   - Enter the path to your audio file
   - The program will output the predicted genre

## Supported Audio Formats

- MP3
- WAV

## Notes

- The first run will take longer as it needs to train the model
- Make sure your audio files are of good quality for better predictions
- The model is saved as 'model.joblib' and the scaler as 'scaler.joblib' for future use 

Data/
├── main.py
├── dataset/
    ├── blues/
    ├── classical/
    ├── country/
    ├── disco/
    ├── hiphop/
    ├── jazz/
    ├── metal/
    ├── pop/
    ├── reggae/
    └── rock/ 