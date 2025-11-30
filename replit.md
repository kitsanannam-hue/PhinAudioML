# PhinAudioTrainer

## Overview
PhinAudioTrainer is a Streamlit-based application for Isan Phin (พิณอีสาน) audio classification. It provides tools for audio preprocessing, feature extraction, data augmentation, CNN/CRNN model training, and comprehensive evaluation metrics for recognizing specific Phin patterns (ลายพิณ).

## Project Architecture

### Directory Structure
```
├── app.py              # Main Streamlit application
├── audio_utils.py      # Audio processing, feature extraction, augmentation
├── model.py            # CNN/CRNN model architectures and training
├── gdrive_utils.py     # Google Drive integration for dataset access
├── experiments/        # Saved experiment results (JSON)
├── models/             # Saved trained models (.keras)
└── attached_assets/    # Reference documentation
```

### Key Components

#### audio_utils.py
- **AudioProcessor**: Load, normalize, trim, segment, and validate audio files
- **FeatureExtractor**: Extract MFCC, Mel Spectrogram, Chroma, and spectral features
- **AudioAugmenter**: Pitch shift, time stretch, noise addition, volume change

#### model.py
- **PhinCNNClassifier**: CNN and CRNN architectures for audio classification
- **TrainingCallback**: Real-time training progress for Streamlit
- **ExperimentTracker**: Log and compare training experiments

#### gdrive_utils.py
- **GoogleDriveClient**: Access audio files from Google Drive via Replit integration

## Features
1. Audio upload from local files or Google Drive
2. Audio validation and quality checking
3. Preprocessing (normalization, silence trimming, segmentation)
4. Feature extraction visualization (MFCC, Mel Spectrogram, Chroma)
5. Data augmentation with audio preview
6. CNN/CRNN model training with real-time progress
7. Evaluation dashboard (confusion matrix, F1 score, classification report)
8. Experiment tracking and comparison
9. Model export and results download

## Running the Application
```bash
streamlit run app.py --server.port 5000
```

## Integrations
- **Google Drive**: For loading audio datasets from cloud storage
- **GitHub**: For version control and experiment tracking

## Recent Changes
- Initial implementation of PhinAudioTrainer
- Added CNN and CRNN model architectures
- Integrated Google Drive for dataset access
- Created comprehensive Streamlit UI with 7 pages

## User Preferences
- Thai language support for class names (ลายพิณ patterns)
- Visual audio analysis with Plotly charts
- Export results in JSON and CSV formats
