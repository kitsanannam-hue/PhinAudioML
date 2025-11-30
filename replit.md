# PhinAudioTrainer

## Overview
PhinAudioTrainer is a comprehensive Streamlit-based application for Isan Phin (พิณอีสาน) audio classification. It provides tools for audio preprocessing, feature extraction, data augmentation, CNN/CRNN model training, hyperparameter tuning, cross-validation, and comprehensive evaluation metrics for recognizing specific Phin patterns (ลายพิณ).

## Project Architecture

### Directory Structure
```
├── app.py              # Main Streamlit application with all pages
├── audio_utils.py      # Audio processing, feature extraction, augmentation
├── model.py            # CNN/CRNN models, hyperparameter tuning, cross-validation
├── gdrive_utils.py     # Google Drive integration for dataset access
├── experiments/        # Saved experiment results (JSON)
├── models/             # Saved trained models (.keras) and version info
├── checkpoints/        # Model checkpoints during training
├── reports/            # Generated model reports (JSON, Markdown)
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
- **HyperparameterTuner**: Grid search hyperparameter optimization
- **CrossValidator**: K-fold stratified cross-validation
- **ModelVersionManager**: Version control for trained models and checkpoints
- **ModelReportGenerator**: Generate comprehensive reports with recommendations

#### gdrive_utils.py
- **GoogleDriveClient**: Access audio files from Google Drive via Replit integration

## Features

### Data Management
1. Audio upload from local files or Google Drive
2. Audio validation and quality checking
3. Preprocessing (normalization, silence trimming, segmentation)
4. Feature extraction visualization (MFCC, Mel Spectrogram, Chroma)
5. Data augmentation with audio preview (preview only)
6. Batch processing for Google Drive folders

### Model Training
7. CNN/CRNN model training with real-time progress
8. Hyperparameter grid search with visualization
9. K-fold cross-validation with statistical analysis

### Evaluation & Results
10. Evaluation dashboard (confusion matrix, F1 score, classification report)
11. Experiment tracking and comparison
12. Model versioning and checkpoint management
13. Exportable reports with recommendations (JSON, Markdown)

## Running the Application
```bash
streamlit run app.py --server.port 5000
```

## Integrations
- **Google Drive**: For loading audio datasets from cloud storage
- **GitHub**: For version control and experiment tracking

## Recent Changes
- Added hyperparameter grid search with CNN/CRNN comparison
- Implemented K-fold cross-validation with statistical metrics
- Created model versioning and checkpoint management system
- Added batch processing for Google Drive folders
- Implemented comprehensive model reports with recommendations
- Enhanced navigation with categorized pages (Data, Training, Results)

## User Preferences
- Thai language support for class names (ลายพิณ patterns)
- Visual audio analysis with Plotly charts
- Export results in JSON, CSV, and Markdown formats
- Cross-validation statistics for model reliability assessment
