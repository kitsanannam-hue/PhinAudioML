import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import librosa
import librosa.display
import matplotlib.pyplot as plt
import io
import os
import json
import tempfile
from datetime import datetime
from typing import List, Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

from audio_utils import AudioProcessor, FeatureExtractor, AudioAugmenter, audio_to_bytes
from model import (PhinCNNClassifier, TrainingCallback, ExperimentTracker, prepare_dataset,
                   HyperparameterTuner, CrossValidator, ModelVersionManager, ModelReportGenerator)

st.set_page_config(
    page_title="PhinAudioTrainer",
    page_icon="🎸",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .stProgress > div > div > div > div {
        background-color: #667eea;
    }
</style>
""", unsafe_allow_html=True)

os.makedirs('experiments', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)
os.makedirs('reports', exist_ok=True)

def init_session_state():
    if 'audio_processor' not in st.session_state:
        st.session_state.audio_processor = AudioProcessor()
    if 'feature_extractor' not in st.session_state:
        st.session_state.feature_extractor = FeatureExtractor()
    if 'augmenter' not in st.session_state:
        st.session_state.augmenter = AudioAugmenter()
    if 'dataset' not in st.session_state:
        st.session_state.dataset = {
            'features': [],
            'labels': [],
            'file_names': [],
            'class_names': [],
            'label_map': {}
        }
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'training_history' not in st.session_state:
        st.session_state.training_history = None
    if 'evaluation_results' not in st.session_state:
        st.session_state.evaluation_results = None
    if 'experiment_tracker' not in st.session_state:
        st.session_state.experiment_tracker = ExperimentTracker()
    if 'X_test' not in st.session_state:
        st.session_state.X_test = None
    if 'y_test' not in st.session_state:
        st.session_state.y_test = None
    if 'version_manager' not in st.session_state:
        st.session_state.version_manager = ModelVersionManager()
    if 'cv_results' not in st.session_state:
        st.session_state.cv_results = None
    if 'tuning_results' not in st.session_state:
        st.session_state.tuning_results = None

init_session_state()

def validate_feature_shape(feature: np.ndarray) -> bool:
    if not isinstance(feature, np.ndarray):
        return False
    if len(feature.shape) != 2:
        return False
    return True

def add_to_dataset(feature: np.ndarray, class_name: str, file_name: str):
    if not validate_feature_shape(feature):
        raise ValueError(f"Invalid feature shape: {feature.shape}. Expected 2D array.")
    
    feature = feature.astype(np.float32)
    
    if class_name not in st.session_state.dataset['class_names']:
        st.session_state.dataset['class_names'].append(class_name)
        st.session_state.dataset['label_map'][class_name] = len(st.session_state.dataset['class_names']) - 1
    
    class_idx = st.session_state.dataset['label_map'][class_name]
    
    st.session_state.dataset['features'].append(feature)
    st.session_state.dataset['labels'].append(class_idx)
    st.session_state.dataset['file_names'].append(file_name)

def get_dataset_stats() -> Dict[str, Any]:
    if not st.session_state.dataset['features']:
        return {'total': 0, 'classes': 0, 'per_class': {}}
    
    class_counts = {}
    for label in st.session_state.dataset['labels']:
        class_name = st.session_state.dataset['class_names'][label]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    return {
        'total': len(st.session_state.dataset['features']),
        'classes': len(st.session_state.dataset['class_names']),
        'per_class': class_counts,
        'feature_shape': st.session_state.dataset['features'][0].shape if st.session_state.dataset['features'] else None
    }

def validate_dataset_for_training() -> Tuple[bool, str]:
    if not st.session_state.dataset['features']:
        return False, "Dataset is empty. Please upload audio files first."
    
    if len(st.session_state.dataset['class_names']) < 2:
        return False, "Need at least 2 classes for classification."
    
    stats = get_dataset_stats()
    for class_name, count in stats['per_class'].items():
        if count < 2:
            return False, f"Class '{class_name}' has only {count} sample(s). Need at least 2 samples per class."
    
    shapes = set(f.shape for f in st.session_state.dataset['features'])
    if len(shapes) > 1:
        return False, f"Inconsistent feature shapes detected: {shapes}"
    
    return True, "Dataset is valid for training."

def plot_waveform(y: np.ndarray, sr: int, title: str = "Waveform") -> go.Figure:
    time = np.linspace(0, len(y) / sr, len(y))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time, y=y, mode='lines', name='Amplitude', 
                             line=dict(color='#667eea', width=1)))
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        template="plotly_white",
        height=300
    )
    return fig

def plot_spectrogram(y: np.ndarray, sr: int, title: str = "Mel Spectrogram") -> go.Figure:
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    fig = go.Figure(data=go.Heatmap(
        z=mel_spec_db,
        colorscale='Viridis',
        colorbar=dict(title='dB')
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time Frames",
        yaxis_title="Mel Frequency Bins",
        template="plotly_white",
        height=300
    )
    return fig

def plot_mfcc(mfcc: np.ndarray, title: str = "MFCC Features") -> go.Figure:
    fig = go.Figure(data=go.Heatmap(
        z=mfcc,
        colorscale='RdBu',
        colorbar=dict(title='MFCC')
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time Frames",
        yaxis_title="MFCC Coefficients",
        template="plotly_white",
        height=300
    )
    return fig

def plot_chroma(chroma: np.ndarray, title: str = "Chroma Features") -> go.Figure:
    pitch_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    fig = go.Figure(data=go.Heatmap(
        z=chroma,
        colorscale='Cividis',
        colorbar=dict(title='Chroma'),
        y=pitch_names
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time Frames",
        yaxis_title="Pitch Class",
        template="plotly_white",
        height=300
    )
    return fig

def plot_training_curves(history: Dict[str, List]) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Loss', 'Accuracy'))
    
    epochs = list(range(1, len(history.get('loss', [])) + 1))
    
    if 'loss' in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history['loss'], name='Train Loss', 
                       line=dict(color='#667eea')),
            row=1, col=1
        )
    if 'val_loss' in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history['val_loss'], name='Val Loss',
                       line=dict(color='#764ba2', dash='dash')),
            row=1, col=1
        )
    
    acc_key = 'accuracy' if 'accuracy' in history else 'sparse_categorical_accuracy'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_sparse_categorical_accuracy'
    
    if acc_key in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history[acc_key], name='Train Accuracy',
                       line=dict(color='#667eea')),
            row=1, col=2
        )
    if val_acc_key in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history[val_acc_key], name='Val Accuracy',
                       line=dict(color='#764ba2', dash='dash')),
            row=1, col=2
        )
    
    fig.update_layout(
        template="plotly_white",
        height=400,
        showlegend=True
    )
    return fig

def plot_confusion_matrix(cm: List[List[int]], class_names: List[str]) -> go.Figure:
    cm_array = np.array(cm)
    
    text = [[str(val) for val in row] for row in cm_array]
    
    fig = go.Figure(data=go.Heatmap(
        z=cm_array,
        x=class_names,
        y=class_names,
        text=text,
        texttemplate="%{text}",
        colorscale='Blues',
        colorbar=dict(title='Count')
    ))
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        template="plotly_white",
        height=400
    )
    return fig

def audio_upload_page():
    st.markdown('<h2>Audio Upload & Validation</h2>', unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Local Upload", "Google Drive"])
    
    with tab1:
        st.markdown("### Upload Audio Files")
        
        class_name = st.text_input("Class Name (ลายพิณ)", placeholder="e.g., lai_yai, lai_noi")
        
        uploaded_files = st.file_uploader(
            "Upload WAV or MP3 files",
            type=['wav', 'mp3'],
            accept_multiple_files=True
        )
        
        if uploaded_files and class_name:
            st.markdown(f"**Uploaded {len(uploaded_files)} files for class: `{class_name}`**")
            
            process_btn = st.button("Process & Add to Dataset", key="process_local")
            
            if process_btn:
                progress_bar = st.progress(0)
                status_text = st.empty()
                success_count = 0
                error_count = 0
                
                for i, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    try:
                        file_bytes = uploaded_file.read()
                        file_format = uploaded_file.name.split('.')[-1]
                        
                        y, sr = st.session_state.audio_processor.load_audio(
                            file_bytes=file_bytes, 
                            file_format=file_format
                        )
                        
                        validation = st.session_state.audio_processor.validate_audio(y)
                        
                        if validation['is_valid']:
                            y = st.session_state.audio_processor.normalize_audio(y)
                            y = st.session_state.audio_processor.trim_silence(y)
                            
                            features = st.session_state.feature_extractor.prepare_cnn_input(
                                y, feature_type='melspectrogram'
                            )
                            
                            add_to_dataset(features, class_name, uploaded_file.name)
                            success_count += 1
                        else:
                            st.warning(f"Skipped {uploaded_file.name}: {', '.join(validation['issues'])}")
                            error_count += 1
                    
                    except Exception as e:
                        st.error(f"Error processing {uploaded_file.name}: {str(e)}")
                        error_count += 1
                    
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                status_text.text("Processing complete!")
                st.success(f"Added {success_count} samples. Dataset now has {len(st.session_state.dataset['features'])} total samples.")
                if error_count > 0:
                    st.warning(f"{error_count} file(s) were skipped due to errors.")
    
    with tab2:
        st.markdown("### Load from Google Drive")
        
        try:
            from gdrive_utils import is_gdrive_connected, get_gdrive_client
            
            if is_gdrive_connected():
                st.success("Google Drive connected")
                
                gdrive_class_name = st.text_input("Class Name for Drive files", 
                                                   placeholder="e.g., lai_yai", key="gdrive_class")
                
                if st.button("List Audio Files from Drive"):
                    try:
                        client = get_gdrive_client()
                        audio_files = client.list_audio_files()
                        
                        if audio_files:
                            st.session_state.gdrive_files = audio_files
                            st.info(f"Found {len(audio_files)} audio files")
                        else:
                            st.warning("No audio files found in Google Drive")
                    except Exception as e:
                        st.error(f"Error listing files: {str(e)}")
                
                if 'gdrive_files' in st.session_state and st.session_state.gdrive_files:
                    selected_files = st.multiselect(
                        "Select files to import",
                        options=[f['name'] for f in st.session_state.gdrive_files]
                    )
                    
                    if selected_files and gdrive_class_name and st.button("Import Selected"):
                        progress = st.progress(0)
                        status = st.empty()
                        success_count = 0
                        
                        try:
                            client = get_gdrive_client()
                            
                            for i, file_name in enumerate(selected_files):
                                status.text(f"Downloading {file_name}...")
                                file_info = next((f for f in st.session_state.gdrive_files if f['name'] == file_name), None)
                                
                                if file_info is None:
                                    continue
                                
                                try:
                                    file_bytes = client.download_file(file_info['id'])
                                    file_format = file_name.split('.')[-1]
                                    
                                    y, sr = st.session_state.audio_processor.load_audio(
                                        file_bytes=file_bytes,
                                        file_format=file_format
                                    )
                                    
                                    y = st.session_state.audio_processor.normalize_audio(y)
                                    y = st.session_state.audio_processor.trim_silence(y)
                                    
                                    features = st.session_state.feature_extractor.prepare_cnn_input(
                                        y, feature_type='melspectrogram'
                                    )
                                    
                                    add_to_dataset(features, gdrive_class_name, file_name)
                                    success_count += 1
                                    
                                except Exception as e:
                                    st.error(f"Error importing {file_name}: {str(e)}")
                                
                                progress.progress((i + 1) / len(selected_files))
                            
                            status.text("Import complete!")
                            st.success(f"Imported {success_count} files!")
                        except Exception as e:
                            st.error(f"Error accessing Google Drive: {str(e)}")
            else:
                st.info("Google Drive not connected. Connect via Replit integrations to access your audio files from the cloud.")
        except ImportError:
            st.info("Google Drive integration module not available.")
        except Exception as e:
            st.info(f"Google Drive integration not available: {str(e)}")
    
    st.markdown("---")
    st.markdown("### Current Dataset")
    
    stats = get_dataset_stats()
    
    if stats['total'] > 0:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Samples", stats['total'])
        with col2:
            st.metric("Classes", stats['classes'])
        with col3:
            if stats['feature_shape']:
                st.metric("Feature Shape", f"{stats['feature_shape'][0]}x{stats['feature_shape'][1]}")
        
        fig = px.bar(
            x=list(stats['per_class'].keys()),
            y=list(stats['per_class'].values()),
            labels={'x': 'Class', 'y': 'Count'},
            title='Samples per Class'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        is_valid, message = validate_dataset_for_training()
        if is_valid:
            st.success(message)
        else:
            st.warning(message)
        
        if st.button("Clear Dataset", type="secondary"):
            st.session_state.dataset = {
                'features': [],
                'labels': [],
                'file_names': [],
                'class_names': [],
                'label_map': {}
            }
            st.rerun()
    else:
        st.info("No samples in dataset yet. Upload audio files to get started.")

def preprocessing_page():
    st.markdown('<h2>Audio Preprocessing</h2>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Upload an audio file to analyze",
        type=['wav', 'mp3'],
        key="preprocess_upload"
    )
    
    if uploaded_file:
        try:
            file_bytes = uploaded_file.read()
            file_format = uploaded_file.name.split('.')[-1]
            
            y, sr = st.session_state.audio_processor.load_audio(
                file_bytes=file_bytes,
                file_format=file_format
            )
            
            st.markdown("### Audio Validation")
            validation = st.session_state.audio_processor.validate_audio(y)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Duration", f"{validation['duration']:.2f}s")
            with col2:
                st.metric("Sample Rate", f"{validation['sample_rate']} Hz")
            with col3:
                st.metric("RMS Level", f"{validation['rms']:.4f}")
            with col4:
                status = "Valid" if validation['is_valid'] else "Issues Found"
                st.metric("Status", status)
            
            if validation['issues']:
                for issue in validation['issues']:
                    st.warning(issue)
            
            st.markdown("### Original Waveform")
            st.plotly_chart(plot_waveform(y, sr, "Original Audio"), use_container_width=True)
            
            st.audio(audio_to_bytes(y, sr), format='audio/wav')
            
            st.markdown("### Preprocessing Options")
            
            col1, col2 = st.columns(2)
            
            with col1:
                normalize = st.checkbox("Normalize Audio", value=True)
                trim = st.checkbox("Trim Silence", value=True)
                trim_db = st.slider("Trim Threshold (dB)", 10, 40, 20) if trim else 20
            
            with col2:
                segment = st.checkbox("Segment Audio", value=False)
                segment_duration = st.slider("Segment Duration (s)", 1.0, 5.0, 3.0) if segment else 3.0
                segment_overlap = st.slider("Overlap", 0.0, 0.9, 0.5) if segment else 0.5
            
            if st.button("Apply Preprocessing"):
                y_processed = y.copy()
                
                if normalize:
                    y_processed = st.session_state.audio_processor.normalize_audio(y_processed)
                    st.success("Audio normalized")
                
                if trim:
                    y_processed = st.session_state.audio_processor.trim_silence(y_processed, trim_db)
                    st.success(f"Silence trimmed (threshold: {trim_db} dB)")
                
                st.markdown("### Processed Waveform")
                st.plotly_chart(plot_waveform(y_processed, sr, "Processed Audio"), use_container_width=True)
                st.audio(audio_to_bytes(y_processed, sr), format='audio/wav')
                
                if segment:
                    segments = st.session_state.audio_processor.segment_audio(
                        y_processed, segment_duration, segment_overlap
                    )
                    st.info(f"Created {len(segments)} segments")
                    
                    if segments:
                        selected_seg = st.selectbox("Preview Segment", range(len(segments)))
                        if selected_seg is not None:
                            st.plotly_chart(
                                plot_waveform(segments[selected_seg], sr, f"Segment {selected_seg + 1}"),
                                use_container_width=True
                            )
                            st.audio(audio_to_bytes(segments[selected_seg], sr), format='audio/wav')
        except Exception as e:
            st.error(f"Error processing audio: {str(e)}")

def feature_extraction_page():
    st.markdown('<h2>Feature Extraction</h2>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Upload an audio file for feature extraction",
        type=['wav', 'mp3'],
        key="feature_upload"
    )
    
    if uploaded_file:
        try:
            file_bytes = uploaded_file.read()
            file_format = uploaded_file.name.split('.')[-1]
            
            y, sr = st.session_state.audio_processor.load_audio(
                file_bytes=file_bytes,
                file_format=file_format
            )
            
            y = st.session_state.audio_processor.normalize_audio(y)
            y = st.session_state.audio_processor.trim_silence(y)
            
            st.audio(audio_to_bytes(y, sr), format='audio/wav')
            
            st.markdown("### Feature Extraction Settings")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                n_mfcc = st.slider("MFCC Coefficients", 10, 40, 13)
            with col2:
                n_mels = st.slider("Mel Bands", 64, 256, 128)
            with col3:
                n_chroma = st.slider("Chroma Bins", 12, 24, 12)
            
            extractor = FeatureExtractor(
                sample_rate=sr,
                n_mfcc=n_mfcc,
                n_mels=n_mels,
                n_chroma=n_chroma
            )
            
            if st.button("Extract Features"):
                with st.spinner("Extracting features..."):
                    features = extractor.extract_all_features(y)
                
                st.markdown("### Mel Spectrogram")
                st.plotly_chart(
                    plot_spectrogram(y, sr, "Mel Spectrogram"),
                    use_container_width=True
                )
                
                st.markdown("### MFCC Features")
                st.plotly_chart(
                    plot_mfcc(features['mfcc'], "MFCC (with Deltas)"),
                    use_container_width=True
                )
                
                st.markdown("### Chroma Features")
                st.plotly_chart(
                    plot_chroma(features['chroma'], "Chromagram"),
                    use_container_width=True
                )
                
                st.markdown("### Spectral Features")
                spectral = features['spectral']
                
                fig = make_subplots(rows=2, cols=2, subplot_titles=(
                    'Spectral Centroid', 'Spectral Bandwidth',
                    'Spectral Rolloff', 'Spectral Contrast'
                ))
                
                fig.add_trace(
                    go.Scatter(y=spectral['centroid'][0], mode='lines', 
                              line=dict(color='#667eea')),
                    row=1, col=1
                )
                fig.add_trace(
                    go.Scatter(y=spectral['bandwidth'][0], mode='lines',
                              line=dict(color='#764ba2')),
                    row=1, col=2
                )
                fig.add_trace(
                    go.Scatter(y=spectral['rolloff'][0], mode='lines',
                              line=dict(color='#667eea')),
                    row=2, col=1
                )
                
                for i, band in enumerate(spectral['contrast']):
                    fig.add_trace(
                        go.Scatter(y=band, mode='lines', name=f'Band {i+1}'),
                        row=2, col=2
                    )
                
                fig.update_layout(height=600, showlegend=False, template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
                
                st.markdown("### Feature Statistics")
                stats_df = pd.DataFrame({
                    'Feature': ['MFCC', 'Mel Spectrogram', 'Chroma'],
                    'Shape': [
                        str(features['mfcc'].shape),
                        str(features['melspectrogram'].shape),
                        str(features['chroma'].shape)
                    ],
                    'Mean': [
                        f"{features['mfcc'].mean():.4f}",
                        f"{features['melspectrogram'].mean():.4f}",
                        f"{features['chroma'].mean():.4f}"
                    ],
                    'Std': [
                        f"{features['mfcc'].std():.4f}",
                        f"{features['melspectrogram'].std():.4f}",
                        f"{features['chroma'].std():.4f}"
                    ]
                })
                st.dataframe(stats_df, use_container_width=True)
        except Exception as e:
            st.error(f"Error extracting features: {str(e)}")

def augmentation_page():
    st.markdown('<h2>Data Augmentation (Preview Only)</h2>', unsafe_allow_html=True)
    
    st.info("This page is for previewing augmentation effects. Augmentations are NOT added to the training dataset to ensure reproducible experiments.")
    
    uploaded_file = st.file_uploader(
        "Upload an audio file for augmentation preview",
        type=['wav', 'mp3'],
        key="augment_upload"
    )
    
    if uploaded_file:
        try:
            file_bytes = uploaded_file.read()
            file_format = uploaded_file.name.split('.')[-1]
            
            y, sr = st.session_state.audio_processor.load_audio(
                file_bytes=file_bytes,
                file_format=file_format
            )
            
            y = st.session_state.audio_processor.normalize_audio(y)
            
            st.markdown("### Original Audio")
            st.plotly_chart(plot_waveform(y, sr, "Original"), use_container_width=True)
            st.audio(audio_to_bytes(y, sr), format='audio/wav')
            
            st.markdown("### Augmentation Options")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Pitch Shift")
                pitch_steps = st.slider("Semitones", -5.0, 5.0, 2.0)
                
                st.markdown("#### Time Stretch")
                stretch_rate = st.slider("Rate", 0.5, 2.0, 1.2)
            
            with col2:
                st.markdown("#### Add Noise")
                noise_factor = st.slider("Noise Factor", 0.001, 0.05, 0.005)
                
                st.markdown("#### Volume Change")
                gain_db = st.slider("Gain (dB)", -10.0, 10.0, 3.0)
            
            if st.button("Generate Augmented Samples (Preview Only)"):
                augmenter = st.session_state.augmenter
                
                st.markdown("### Augmented Samples (Preview)")
                
                try:
                    y_pitch = augmenter.pitch_shift(y, n_steps=pitch_steps)
                    st.markdown(f"**Pitch Shifted ({pitch_steps:+.1f} semitones)**")
                    st.plotly_chart(plot_waveform(y_pitch, sr, "Pitch Shifted"), use_container_width=True)
                    st.audio(audio_to_bytes(y_pitch, sr), format='audio/wav')
                except Exception as e:
                    st.error(f"Pitch shift error: {str(e)}")
                
                try:
                    y_stretch = augmenter.time_stretch(y, rate=stretch_rate)
                    st.markdown(f"**Time Stretched (rate: {stretch_rate:.2f})**")
                    st.plotly_chart(plot_waveform(y_stretch, sr, "Time Stretched"), use_container_width=True)
                    st.audio(audio_to_bytes(y_stretch, sr), format='audio/wav')
                except Exception as e:
                    st.error(f"Time stretch error: {str(e)}")
                
                try:
                    y_noise = augmenter.add_noise(y, noise_factor=noise_factor)
                    st.markdown(f"**Noise Added (factor: {noise_factor:.4f})**")
                    st.plotly_chart(plot_waveform(y_noise, sr, "With Noise"), use_container_width=True)
                    st.audio(audio_to_bytes(y_noise, sr), format='audio/wav')
                except Exception as e:
                    st.error(f"Add noise error: {str(e)}")
                
                try:
                    y_vol = augmenter.change_volume(y, gain_db=gain_db)
                    st.markdown(f"**Volume Changed ({gain_db:+.1f} dB)**")
                    st.plotly_chart(plot_waveform(y_vol, sr, "Volume Changed"), use_container_width=True)
                    st.audio(audio_to_bytes(y_vol, sr), format='audio/wav')
                except Exception as e:
                    st.error(f"Volume change error: {str(e)}")
        except Exception as e:
            st.error(f"Error loading audio: {str(e)}")

def training_page():
    st.markdown('<h2>Model Training</h2>', unsafe_allow_html=True)
    
    is_valid, message = validate_dataset_for_training()
    
    if not is_valid:
        st.warning(message)
        st.info("Please upload audio files in the 'Audio Upload' section.")
        return
    
    st.success(message)
    
    st.markdown("### Dataset Summary")
    stats = get_dataset_stats()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", stats['total'])
    with col2:
        st.metric("Classes", stats['classes'])
    with col3:
        if stats['feature_shape']:
            st.metric("Feature Shape", f"{stats['feature_shape'][0]}x{stats['feature_shape'][1]}")
    
    st.markdown("### Training Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox("Model Architecture", ["cnn", "crnn"])
        epochs = st.slider("Epochs", 10, 200, 50)
        batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=2)
    
    with col2:
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001
        )
        test_size = st.slider("Test Split", 0.1, 0.3, 0.2)
        val_size = st.slider("Validation Split", 0.0, 0.2, 0.1)
    
    st.markdown("### Early Stopping")
    col1, col2 = st.columns(2)
    with col1:
        early_stopping_patience = st.slider("Early Stopping Patience", 3, 20, 10)
    with col2:
        reduce_lr_patience = st.slider("Reduce LR Patience", 2, 10, 5)
    
    if st.button("Start Training", type="primary"):
        try:
            X = np.array(st.session_state.dataset['features'], dtype=np.float32)
            y = np.array(st.session_state.dataset['labels'], dtype=np.int32)
            
            if len(X.shape) == 3:
                X = X[..., np.newaxis]
            
            input_shape = X.shape[1:]
            num_classes = len(st.session_state.dataset['class_names'])
            
            st.info(f"Dataset: {X.shape[0]} samples, Input shape: {input_shape}, Classes: {num_classes}")
            
            if val_size > 0:
                X_train, X_val, X_test, y_train, y_val, y_test = prepare_dataset(
                    st.session_state.dataset['features'],
                    st.session_state.dataset['labels'],
                    test_size=test_size,
                    val_size=val_size
                )
            else:
                X_train, X_test, y_train, y_test = prepare_dataset(
                    st.session_state.dataset['features'],
                    st.session_state.dataset['labels'],
                    test_size=test_size,
                    val_size=0
                )
                X_val, y_val = None, None
            
            st.markdown("### Model Summary")
            
            model = PhinCNNClassifier(
                input_shape=input_shape,
                num_classes=num_classes,
                model_type=model_type
            )
            model.class_names = st.session_state.dataset['class_names'].copy()
            model.build_model()
            model.compile_model(learning_rate=learning_rate)
            
            with st.expander("View Model Architecture"):
                st.text(model.get_model_summary())
            
            st.markdown("### Training Progress")
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            training_callback = TrainingCallback(
                progress_bar=progress_bar,
                status_text=status_text
            )
            
            with st.spinner("Training model..."):
                history = model.train(
                    X_train, y_train,
                    X_val, y_val,
                    epochs=epochs,
                    batch_size=batch_size,
                    early_stopping_patience=early_stopping_patience,
                    reduce_lr_patience=reduce_lr_patience,
                    progress_callback=training_callback
                )
            
            st.session_state.model = model
            st.session_state.training_history = history
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            
            st.success("Training completed!")
            
            st.markdown("### Training Curves")
            st.plotly_chart(plot_training_curves(history), use_container_width=True)
            
            st.markdown("### Test Set Evaluation")
            results = model.evaluate(X_test, y_test)
            st.session_state.evaluation_results = results
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Test Accuracy", f"{results['accuracy']*100:.2f}%")
            with col2:
                st.metric("Test F1 Score", f"{results['f1_score']:.4f}")
            with col3:
                st.metric("Test Loss", f"{results['loss']:.4f}")
            
            config = {
                'model_type': model_type,
                'epochs': epochs,
                'actual_epochs': len(history.get('loss', [])),
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'test_size': test_size,
                'val_size': val_size,
                'input_shape': list(input_shape),
                'num_classes': num_classes,
                'class_names': st.session_state.dataset['class_names'].copy(),
                'label_map': st.session_state.dataset['label_map'].copy()
            }
            
            experiment_path = st.session_state.experiment_tracker.log_experiment(
                name=f"phin_{model_type}",
                config=config,
                results=results,
                history=history
            )
            
            st.info(f"Experiment saved to: {experiment_path}")
            
        except Exception as e:
            st.error(f"Training error: {str(e)}")
            import traceback
            st.text(traceback.format_exc())

def evaluation_page():
    st.markdown('<h2>Model Evaluation</h2>', unsafe_allow_html=True)
    
    if st.session_state.model is None:
        st.warning("No trained model available. Please train a model first.")
        return
    
    if st.session_state.evaluation_results is None:
        st.warning("No evaluation results available. Please train a model first.")
        return
    
    model = st.session_state.model
    results = st.session_state.evaluation_results
    history = st.session_state.training_history
    
    st.markdown("### Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{results['accuracy']*100:.2f}%")
    with col2:
        st.metric("F1 Score", f"{results['f1_score']:.4f}")
    with col3:
        st.metric("Loss", f"{results['loss']:.4f}")
    with col4:
        epochs_trained = len(history.get('loss', []))
        st.metric("Epochs Trained", epochs_trained)
    
    st.markdown("### Training History")
    st.plotly_chart(plot_training_curves(history), use_container_width=True)
    
    st.markdown("### Confusion Matrix")
    cm = results['confusion_matrix']
    class_names = model.class_names or [f"Class {i}" for i in range(len(cm))]
    st.plotly_chart(plot_confusion_matrix(cm, class_names), use_container_width=True)
    
    st.markdown("### Classification Report")
    report = results.get('classification_report', {})
    
    report_data = []
    for class_name, metrics in report.items():
        if isinstance(metrics, dict):
            report_data.append({
                'Class': class_name,
                'Precision': f"{metrics.get('precision', 0):.4f}",
                'Recall': f"{metrics.get('recall', 0):.4f}",
                'F1-Score': f"{metrics.get('f1-score', 0):.4f}",
                'Support': int(metrics.get('support', 0))
            })
    
    if report_data:
        report_df = pd.DataFrame(report_data)
        st.dataframe(report_df, use_container_width=True)
    
    st.markdown("### Save Model")
    
    model_name = st.text_input("Model Name", value=f"phin_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    
    if st.button("Save Model"):
        try:
            model_path = f"models/{model_name}.keras"
            model.save_model(model_path)
            st.success(f"Model saved to: {model_path}")
        except Exception as e:
            st.error(f"Error saving model: {str(e)}")
    
    st.markdown("### Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            results_json = json.dumps({
                'accuracy': results['accuracy'],
                'f1_score': results['f1_score'],
                'loss': results['loss'],
                'confusion_matrix': results['confusion_matrix'],
                'classification_report': results.get('classification_report', {}),
                'training_history': history,
                'class_names': model.class_names
            }, indent=2, default=str)
            
            st.download_button(
                label="Download Results (JSON)",
                data=results_json,
                file_name=f"results_{model_name}.json",
                mime="application/json"
            )
        except Exception as e:
            st.error(f"Error creating JSON export: {str(e)}")
    
    with col2:
        try:
            results_csv_data = {
                'Metric': ['Accuracy', 'F1 Score', 'Loss', 'Epochs'],
                'Value': [results['accuracy'], results['f1_score'], 
                         results['loss'], len(history.get('loss', []))]
            }
            results_csv = pd.DataFrame(results_csv_data).to_csv(index=False)
            
            st.download_button(
                label="Download Metrics (CSV)",
                data=results_csv,
                file_name=f"metrics_{model_name}.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Error creating CSV export: {str(e)}")

def experiments_page():
    st.markdown('<h2>Experiment Tracking</h2>', unsafe_allow_html=True)
    
    try:
        experiments = st.session_state.experiment_tracker.load_experiments()
    except Exception as e:
        st.error(f"Error loading experiments: {str(e)}")
        experiments = []
    
    if not experiments:
        st.info("No experiments recorded yet. Train a model to create experiments.")
        return
    
    st.markdown(f"### {len(experiments)} Experiments Found")
    
    exp_summary = []
    for exp in experiments:
        exp_summary.append({
            'Name': exp.get('name', 'Unknown'),
            'Date': exp.get('timestamp', '')[:19],
            'Model': exp.get('config', {}).get('model_type', 'N/A'),
            'Accuracy': f"{exp.get('results', {}).get('accuracy', 0)*100:.2f}%",
            'F1 Score': f"{exp.get('results', {}).get('f1_score', 0):.4f}",
            'Epochs': len(exp.get('history', {}).get('loss', []))
        })
    
    exp_df = pd.DataFrame(exp_summary)
    st.dataframe(exp_df, use_container_width=True)
    
    st.markdown("### Accuracy Comparison")
    
    try:
        accuracies = [float(acc.strip('%'))/100 for acc in exp_df['Accuracy']]
        fig = px.bar(
            x=exp_df['Name'],
            y=accuracies,
            labels={'y': 'Accuracy', 'x': 'Experiment'},
            title='Experiment Accuracy Comparison'
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not create comparison chart: {str(e)}")
    
    st.markdown("### Best Experiment")
    try:
        best = st.session_state.experiment_tracker.get_best_experiment()
        
        if best:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Best Model", best.get('name', 'Unknown'))
            with col2:
                st.metric("Accuracy", f"{best.get('results', {}).get('accuracy', 0)*100:.2f}%")
            with col3:
                st.metric("F1 Score", f"{best.get('results', {}).get('f1_score', 0):.4f}")
            
            with st.expander("View Best Experiment Details"):
                st.json(best.get('config', {}))
    except Exception as e:
        st.warning(f"Could not load best experiment: {str(e)}")

def hyperparameter_tuning_page():
    st.markdown('<h2>Hyperparameter Tuning</h2>', unsafe_allow_html=True)
    
    is_valid, message = validate_dataset_for_training()
    if not is_valid:
        st.warning(message)
        st.info("Please upload audio files in the 'Audio Upload' section first.")
        return
    
    st.success(message)
    stats = get_dataset_stats()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", stats['total'])
    with col2:
        st.metric("Classes", stats['classes'])
    with col3:
        if stats['feature_shape']:
            st.metric("Feature Shape", f"{stats['feature_shape'][0]}x{stats['feature_shape'][1]}")
    
    st.markdown("### Grid Search Configuration")
    st.info("Define the parameter ranges for grid search. All combinations will be tested.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_types = st.multiselect(
            "Model Architectures",
            options=['cnn', 'crnn'],
            default=['cnn', 'crnn']
        )
        
        learning_rates = st.multiselect(
            "Learning Rates",
            options=[0.0001, 0.0005, 0.001, 0.005],
            default=[0.001, 0.0005]
        )
    
    with col2:
        batch_sizes = st.multiselect(
            "Batch Sizes",
            options=[8, 16, 32, 64],
            default=[16, 32]
        )
        
        epochs_per_trial = st.slider("Epochs per Trial", 10, 50, 20)
    
    if not model_types or not learning_rates or not batch_sizes:
        st.warning("Please select at least one option for each parameter.")
        return
    
    param_grid = {
        'model_type': model_types,
        'learning_rate': learning_rates,
        'batch_size': batch_sizes
    }
    
    total_combinations = len(model_types) * len(learning_rates) * len(batch_sizes)
    st.info(f"Total combinations to test: {total_combinations}")
    
    if st.button("Start Grid Search", type="primary"):
        try:
            X = np.array(st.session_state.dataset['features'], dtype=np.float32)
            y = np.array(st.session_state.dataset['labels'], dtype=np.int32)
            
            if len(X.shape) == 3:
                X = X[..., np.newaxis]
            
            X_train, X_val, X_test, y_train, y_val, y_test = prepare_dataset(
                st.session_state.dataset['features'],
                st.session_state.dataset['labels'],
                test_size=0.2,
                val_size=0.1
            )
            
            tuner = HyperparameterTuner(
                input_shape=X.shape[1:],
                num_classes=len(st.session_state.dataset['class_names']),
                class_names=st.session_state.dataset['class_names'].copy()
            )
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def progress_callback(i, total, params):
                progress_bar.progress((i + 1) / total)
                status_text.text(f"Trial {i+1}/{total}: {params}")
            
            with st.spinner("Running grid search..."):
                results = tuner.run_grid_search(
                    X_train, y_train,
                    X_val, y_val,
                    param_grid,
                    epochs=epochs_per_trial,
                    progress_callback=progress_callback
                )
            
            st.session_state.tuning_results = results
            
            st.success(f"Grid search complete! Tested {len(results)} configurations.")
            
            st.markdown("### Results")
            results_df = tuner.get_results_dataframe()
            st.dataframe(results_df, use_container_width=True)
            
            st.markdown("### Best Configuration")
            best = tuner.get_best_params()
            if best:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Best Model Type", best.get('model_type', 'N/A').upper())
                with col2:
                    st.metric("Best Learning Rate", best.get('learning_rate', 'N/A'))
                with col3:
                    st.metric("Best Batch Size", best.get('batch_size', 'N/A'))
                
                st.metric("Best Accuracy", f"{results[0]['accuracy']*100:.2f}%")
            
            fig = px.scatter(
                results_df,
                x='learning_rate',
                y='accuracy',
                color='model_type',
                size='batch_size',
                title='Hyperparameter Tuning Results'
            )
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Grid search error: {str(e)}")
            import traceback
            st.text(traceback.format_exc())

def cross_validation_page():
    st.markdown('<h2>K-Fold Cross-Validation</h2>', unsafe_allow_html=True)
    
    is_valid, message = validate_dataset_for_training()
    if not is_valid:
        st.warning(message)
        st.info("Please upload audio files in the 'Audio Upload' section first.")
        return
    
    st.success(message)
    stats = get_dataset_stats()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Samples", stats['total'])
    with col2:
        st.metric("Classes", stats['classes'])
    with col3:
        if stats['feature_shape']:
            st.metric("Feature Shape", f"{stats['feature_shape'][0]}x{stats['feature_shape'][1]}")
    
    st.markdown("### Cross-Validation Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_folds = st.slider("Number of Folds", 3, 10, 5)
        model_type = st.selectbox("Model Type", ['cnn', 'crnn'])
    
    with col2:
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005],
            value=0.001
        )
        epochs = st.slider("Epochs per Fold", 10, 100, 30)
        batch_size = st.selectbox("Batch Size", [8, 16, 32, 64], index=2)
    
    if st.button("Run Cross-Validation", type="primary"):
        try:
            X = np.array(st.session_state.dataset['features'], dtype=np.float32)
            y = np.array(st.session_state.dataset['labels'], dtype=np.int32)
            
            if len(X.shape) == 3:
                X = X[..., np.newaxis]
            
            model_config = {
                'model_type': model_type,
                'learning_rate': learning_rate,
                'class_names': st.session_state.dataset['class_names'].copy()
            }
            
            cv = CrossValidator(n_splits=n_folds)
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def progress_callback(fold, total):
                progress_bar.progress((fold + 1) / total)
                status_text.text(f"Training fold {fold + 1}/{total}...")
            
            with st.spinner("Running cross-validation..."):
                cv_results = cv.run_kfold(
                    X, y,
                    model_config,
                    epochs=epochs,
                    batch_size=batch_size,
                    progress_callback=progress_callback
                )
            
            st.session_state.cv_results = cv_results
            
            st.success("Cross-validation complete!")
            
            st.markdown("### Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Mean Accuracy",
                    f"{cv_results['mean_accuracy']*100:.2f}%",
                    delta=f"+/- {cv_results['std_accuracy']*100:.2f}%"
                )
            with col2:
                st.metric(
                    "Mean F1 Score",
                    f"{cv_results['mean_f1']:.4f}",
                    delta=f"+/- {cv_results['std_f1']:.4f}"
                )
            with col3:
                st.metric(
                    "Mean Loss",
                    f"{cv_results['mean_loss']:.4f}",
                    delta=f"+/- {cv_results['std_loss']:.4f}"
                )
            
            st.markdown("### Fold Results")
            fold_data = []
            for fr in cv_results['fold_results']:
                fold_data.append({
                    'Fold': fr['fold'],
                    'Accuracy': f"{fr.get('accuracy', 0)*100:.2f}%",
                    'F1 Score': f"{fr.get('f1_score', 0):.4f}",
                    'Loss': f"{fr.get('loss', 0):.4f}",
                    'Epochs': fr.get('epochs_trained', 0)
                })
            
            fold_df = pd.DataFrame(fold_data)
            st.dataframe(fold_df, use_container_width=True)
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=[f"Fold {fr['fold']}" for fr in cv_results['fold_results']],
                y=[fr.get('accuracy', 0) for fr in cv_results['fold_results']],
                name='Accuracy'
            ))
            fig.add_hline(y=cv_results['mean_accuracy'], line_dash="dash", 
                         annotation_text=f"Mean: {cv_results['mean_accuracy']*100:.2f}%")
            fig.update_layout(title="Accuracy per Fold", yaxis_title="Accuracy")
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Cross-validation error: {str(e)}")
            import traceback
            st.text(traceback.format_exc())

def model_versions_page():
    st.markdown('<h2>Model Versioning</h2>', unsafe_allow_html=True)
    
    versions = st.session_state.version_manager.list_versions()
    
    tab1, tab2, tab3 = st.tabs(["Saved Versions", "Save New Version", "Checkpoints"])
    
    with tab1:
        if not versions:
            st.info("No model versions saved yet. Train a model and save it from the Evaluation page.")
        else:
            st.markdown(f"### {len(versions)} Model Versions")
            
            version_data = []
            for v in versions:
                version_data.append({
                    'Version': v['version'],
                    'Name': v['name'],
                    'Type': v.get('model_type', 'N/A').upper(),
                    'Accuracy': f"{v['results'].get('accuracy', 0)*100:.2f}%" if v.get('results') else 'N/A',
                    'F1 Score': f"{v['results'].get('f1_score', 0):.4f}" if v.get('results') else 'N/A',
                    'Created': v.get('created_at', '')[:19]
                })
            
            version_df = pd.DataFrame(version_data)
            st.dataframe(version_df, use_container_width=True)
            
            best = st.session_state.version_manager.get_best_version()
            if best:
                st.markdown("### Best Model")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Version", best['name'])
                with col2:
                    st.metric("Accuracy", f"{best['results'].get('accuracy', 0)*100:.2f}%")
                with col3:
                    st.metric("Type", best.get('model_type', 'N/A').upper())
            
            st.markdown("### Load Model Version")
            version_to_load = st.selectbox(
                "Select Version to Load",
                options=[v['version'] for v in versions],
                format_func=lambda x: f"v{x} - {next((v['name'] for v in versions if v['version'] == x), 'Unknown')}"
            )
            
            if st.button("Load Selected Version"):
                try:
                    loaded_model = st.session_state.version_manager.load_version(version_to_load)
                    if loaded_model:
                        st.session_state.model = loaded_model
                        st.success(f"Loaded model version {version_to_load}")
                    else:
                        st.error("Could not load model version")
                except Exception as e:
                    st.error(f"Error loading model: {str(e)}")
    
    with tab2:
        if st.session_state.model is None:
            st.warning("No trained model available. Train a model first.")
        else:
            st.markdown("### Save Current Model as New Version")
            
            version_name = st.text_input(
                "Version Name",
                value=f"v{st.session_state.version_manager.versions['next_version']}"
            )
            
            if st.button("Save Version"):
                try:
                    config = {
                        'model_type': st.session_state.model.model_type,
                        'input_shape': list(st.session_state.model.input_shape) if st.session_state.model.input_shape else None,
                        'class_names': st.session_state.model.class_names
                    }
                    
                    results = st.session_state.evaluation_results or {
                        'accuracy': 0, 'f1_score': 0, 'loss': 0
                    }
                    
                    path = st.session_state.version_manager.save_version(
                        st.session_state.model,
                        config,
                        results,
                        name=version_name
                    )
                    st.success(f"Model saved as version: {version_name}")
                    st.info(f"Path: {path}")
                except Exception as e:
                    st.error(f"Error saving version: {str(e)}")
    
    with tab3:
        checkpoints = st.session_state.version_manager.list_checkpoints()
        
        if not checkpoints:
            st.info("No checkpoints saved yet.")
        else:
            st.markdown(f"### {len(checkpoints)} Checkpoints")
            
            checkpoint_data = []
            for cp in checkpoints:
                checkpoint_data.append({
                    'Epoch': cp.get('epoch', 'N/A'),
                    'Accuracy': f"{cp['metrics'].get('accuracy', 0)*100:.2f}%" if cp.get('metrics') else 'N/A',
                    'Loss': f"{cp['metrics'].get('loss', 0):.4f}" if cp.get('metrics') else 'N/A',
                    'Created': cp.get('created_at', '')[:19]
                })
            
            checkpoint_df = pd.DataFrame(checkpoint_data)
            st.dataframe(checkpoint_df, use_container_width=True)

def batch_processing_page():
    st.markdown('<h2>Batch Processing (Google Drive)</h2>', unsafe_allow_html=True)
    
    try:
        from gdrive_utils import is_gdrive_connected, get_gdrive_client
        
        if not is_gdrive_connected():
            st.warning("Google Drive not connected. Please connect via Replit integrations.")
            return
        
        st.success("Google Drive connected")
        
        st.markdown("### Batch Import from Folder")
        
        if st.button("List Google Drive Folders"):
            try:
                client = get_gdrive_client()
                folders = client.list_folders()
                st.session_state.gdrive_folders = folders
                st.info(f"Found {len(folders)} folders")
            except Exception as e:
                st.error(f"Error listing folders: {str(e)}")
        
        if 'gdrive_folders' in st.session_state and st.session_state.gdrive_folders:
            folder_names = {f['id']: f['name'] for f in st.session_state.gdrive_folders}
            
            selected_folder_id = st.selectbox(
                "Select Folder",
                options=list(folder_names.keys()),
                format_func=lambda x: folder_names.get(x, 'Unknown')
            )
            
            class_name = st.text_input(
                "Class Name for all files in folder",
                placeholder="e.g., lai_yai"
            )
            
            if selected_folder_id and class_name and st.button("Import All Audio Files from Folder"):
                try:
                    client = get_gdrive_client()
                    audio_files = client.list_audio_files(folder_id=selected_folder_id)
                    
                    if not audio_files:
                        st.warning("No audio files found in selected folder")
                        return
                    
                    st.info(f"Found {len(audio_files)} audio files. Starting batch import...")
                    
                    progress = st.progress(0)
                    status = st.empty()
                    success_count = 0
                    error_count = 0
                    
                    for i, file_info in enumerate(audio_files):
                        status.text(f"Processing {file_info['name']}...")
                        
                        try:
                            file_bytes = client.download_file(file_info['id'])
                            file_format = file_info['name'].split('.')[-1]
                            
                            y, sr = st.session_state.audio_processor.load_audio(
                                file_bytes=file_bytes,
                                file_format=file_format
                            )
                            
                            validation = st.session_state.audio_processor.validate_audio(y)
                            
                            if validation['is_valid']:
                                y = st.session_state.audio_processor.normalize_audio(y)
                                y = st.session_state.audio_processor.trim_silence(y)
                                
                                features = st.session_state.feature_extractor.prepare_cnn_input(
                                    y, feature_type='melspectrogram'
                                )
                                
                                add_to_dataset(features, class_name, file_info['name'])
                                success_count += 1
                            else:
                                error_count += 1
                        except Exception as e:
                            error_count += 1
                        
                        progress.progress((i + 1) / len(audio_files))
                    
                    status.text("Batch import complete!")
                    st.success(f"Successfully imported {success_count} files. {error_count} files skipped due to errors.")
                    
                except Exception as e:
                    st.error(f"Batch import error: {str(e)}")
        
        st.markdown("---")
        st.markdown("### Current Dataset")
        stats = get_dataset_stats()
        if stats['total'] > 0:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Samples", stats['total'])
            with col2:
                st.metric("Classes", stats['classes'])
            
            fig = px.bar(
                x=list(stats['per_class'].keys()),
                y=list(stats['per_class'].values()),
                labels={'x': 'Class', 'y': 'Count'},
                title='Samples per Class'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No samples in dataset yet.")
            
    except ImportError:
        st.warning("Google Drive integration module not available.")
    except Exception as e:
        st.error(f"Error: {str(e)}")

def reports_page():
    st.markdown('<h2>Model Reports</h2>', unsafe_allow_html=True)
    
    if st.session_state.model is None or st.session_state.evaluation_results is None:
        st.warning("No trained model or evaluation results available. Please train and evaluate a model first.")
        return
    
    st.markdown("### Generate Comprehensive Report")
    
    report_name = st.text_input(
        "Report Name",
        value=f"phin_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    
    include_cv = st.checkbox(
        "Include Cross-Validation Results",
        value=st.session_state.cv_results is not None,
        disabled=st.session_state.cv_results is None
    )
    
    if st.button("Generate Report", type="primary"):
        try:
            report_gen = ModelReportGenerator()
            
            cv_results = st.session_state.cv_results if include_cv else None
            
            report = report_gen.generate_report(
                model=st.session_state.model,
                results=st.session_state.evaluation_results,
                history=st.session_state.training_history or {},
                config={
                    'model_type': st.session_state.model.model_type,
                    'class_names': st.session_state.model.class_names,
                    'input_shape': list(st.session_state.model.input_shape) if st.session_state.model.input_shape else None
                },
                cv_results=cv_results
            )
            
            st.success("Report generated successfully!")
            
            st.markdown("### Report Preview")
            
            st.markdown("#### Model Information")
            model_info = report.get('model_info', {})
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Architecture:** {model_info.get('type', 'N/A').upper()}")
                st.write(f"**Input Shape:** {model_info.get('input_shape', 'N/A')}")
            with col2:
                st.write(f"**Classes:** {model_info.get('num_classes', 'N/A')}")
                st.write(f"**Class Names:** {', '.join(model_info.get('class_names', []))}")
            
            st.markdown("#### Performance Metrics")
            perf = report.get('performance', {})
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", f"{perf.get('accuracy', 0)*100:.2f}%")
            with col2:
                st.metric("F1 Score", f"{perf.get('f1_score', 0):.4f}")
            with col3:
                st.metric("Loss", f"{perf.get('loss', 0):.4f}")
            
            if 'cross_validation' in report:
                st.markdown("#### Cross-Validation Results")
                cv = report['cross_validation']
                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Folds:** {cv.get('n_folds', 'N/A')}")
                    st.write(f"**Mean Accuracy:** {cv.get('mean_accuracy', 0)*100:.2f}% (+/- {cv.get('std_accuracy', 0)*100:.2f}%)")
                with col2:
                    st.write(f"**Mean F1:** {cv.get('mean_f1', 0):.4f} (+/- {cv.get('std_f1', 0):.4f})")
            
            st.markdown("#### Recommendations")
            for rec in report.get('recommendations', []):
                st.info(rec)
            
            st.markdown("### Export Report")
            col1, col2 = st.columns(2)
            
            with col1:
                json_path = f"reports/{report_name}.json"
                report_gen.export_json(json_path)
                
                with open(json_path, 'r') as f:
                    json_content = f.read()
                
                st.download_button(
                    label="Download JSON Report",
                    data=json_content,
                    file_name=f"{report_name}.json",
                    mime="application/json"
                )
            
            with col2:
                md_path = f"reports/{report_name}.md"
                report_gen.export_markdown(md_path)
                
                with open(md_path, 'r') as f:
                    md_content = f.read()
                
                st.download_button(
                    label="Download Markdown Report",
                    data=md_content,
                    file_name=f"{report_name}.md",
                    mime="text/markdown"
                )
            
            st.info(f"Reports saved to: {json_path} and {md_path}")
            
        except Exception as e:
            st.error(f"Error generating report: {str(e)}")
            import traceback
            st.text(traceback.format_exc())

def main():
    st.sidebar.markdown('<div class="main-header">PhinAudioTrainer</div>', unsafe_allow_html=True)
    st.sidebar.markdown('<div class="sub-header">Isan Phin Sound Classification</div>', unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    st.sidebar.markdown("#### Data")
    data_pages = {
        "Audio Upload": audio_upload_page,
        "Preprocessing": preprocessing_page,
        "Feature Extraction": feature_extraction_page,
        "Data Augmentation": augmentation_page,
        "Batch Processing": batch_processing_page,
    }
    
    st.sidebar.markdown("#### Training")
    training_pages = {
        "Model Training": training_page,
        "Hyperparameter Tuning": hyperparameter_tuning_page,
        "Cross-Validation": cross_validation_page,
    }
    
    st.sidebar.markdown("#### Results")
    result_pages = {
        "Evaluation": evaluation_page,
        "Experiments": experiments_page,
        "Model Versions": model_versions_page,
        "Reports": reports_page,
    }
    
    all_pages = {**data_pages, **training_pages, **result_pages}
    
    selection = st.sidebar.radio("Navigation", list(all_pages.keys()), label_visibility="collapsed")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Quick Stats")
    
    stats = get_dataset_stats()
    if stats['total'] > 0:
        st.sidebar.metric("Dataset Size", stats['total'])
        st.sidebar.metric("Classes", stats['classes'])
    else:
        st.sidebar.info("No data loaded")
    
    if st.session_state.model:
        st.sidebar.success("Model: Trained")
    else:
        st.sidebar.info("Model: Not trained")
    
    all_pages[selection]()

if __name__ == "__main__":
    main()
