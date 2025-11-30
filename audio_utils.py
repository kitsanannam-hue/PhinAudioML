import numpy as np
import librosa
import librosa.display
import soundfile as sf
from scipy import signal
from pydub import AudioSegment
import io
import os
from typing import Tuple, Optional, List, Dict, Any
import tempfile


class AudioProcessor:
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
    
    def load_audio(self, file_path: str = None, file_bytes: bytes = None, 
                   file_format: str = None) -> Tuple[np.ndarray, int]:
        if file_bytes is not None:
            with tempfile.NamedTemporaryFile(suffix=f'.{file_format or "wav"}', delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name
            try:
                y, sr = librosa.load(tmp_path, sr=self.sample_rate)
            finally:
                os.unlink(tmp_path)
        else:
            y, sr = librosa.load(file_path, sr=self.sample_rate)
        return y, sr
    
    def normalize_audio(self, y: np.ndarray) -> np.ndarray:
        max_val = np.max(np.abs(y))
        if max_val > 0:
            return y / max_val
        return y
    
    def trim_silence(self, y: np.ndarray, top_db: int = 20) -> np.ndarray:
        y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
        return y_trimmed
    
    def segment_audio(self, y: np.ndarray, segment_duration: float = 3.0, 
                      overlap: float = 0.5) -> List[np.ndarray]:
        segment_samples = int(segment_duration * self.sample_rate)
        hop_samples = int(segment_samples * (1 - overlap))
        
        segments = []
        start = 0
        while start + segment_samples <= len(y):
            segment = y[start:start + segment_samples]
            segments.append(segment)
            start += hop_samples
        
        if start < len(y) and len(y) - start > segment_samples * 0.5:
            last_segment = y[-segment_samples:]
            if len(last_segment) == segment_samples:
                segments.append(last_segment)
        
        return segments
    
    def validate_audio(self, y: np.ndarray) -> Dict[str, Any]:
        duration = len(y) / self.sample_rate
        rms = np.sqrt(np.mean(y**2))
        peak = np.max(np.abs(y))
        zero_crossings = np.sum(np.abs(np.diff(np.sign(y)))) / 2
        zcr = zero_crossings / len(y)
        
        is_valid = True
        issues = []
        
        if duration < 0.5:
            is_valid = False
            issues.append("Audio too short (< 0.5 seconds)")
        
        if rms < 0.001:
            is_valid = False
            issues.append("Audio level too low (possibly silent)")
        
        if peak > 0.99:
            issues.append("Audio may be clipping")
        
        return {
            'is_valid': is_valid,
            'duration': duration,
            'sample_rate': self.sample_rate,
            'rms': float(rms),
            'peak': float(peak),
            'zero_crossing_rate': float(zcr),
            'issues': issues
        }


class FeatureExtractor:
    def __init__(self, sample_rate: int = 22050, n_mfcc: int = 13, 
                 n_mels: int = 128, n_chroma: int = 12):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.n_chroma = n_chroma
    
    def extract_mfcc(self, y: np.ndarray, delta: bool = True) -> np.ndarray:
        mfcc = librosa.feature.mfcc(y=y, sr=self.sample_rate, n_mfcc=self.n_mfcc)
        
        if delta:
            mfcc_delta = librosa.feature.delta(mfcc)
            mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
            features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
        else:
            features = mfcc
        
        return features
    
    def extract_melspectrogram(self, y: np.ndarray) -> np.ndarray:
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sample_rate, n_mels=self.n_mels
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_chroma(self, y: np.ndarray) -> np.ndarray:
        chroma = librosa.feature.chroma_stft(
            y=y, sr=self.sample_rate, n_chroma=self.n_chroma
        )
        return chroma
    
    def extract_spectral_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=self.sample_rate)
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=self.sample_rate)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sample_rate)
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=self.sample_rate)
        
        return {
            'centroid': spectral_centroid,
            'bandwidth': spectral_bandwidth,
            'rolloff': spectral_rolloff,
            'contrast': spectral_contrast
        }
    
    def extract_all_features(self, y: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            'mfcc': self.extract_mfcc(y),
            'melspectrogram': self.extract_melspectrogram(y),
            'chroma': self.extract_chroma(y),
            'spectral': self.extract_spectral_features(y)
        }
    
    def prepare_cnn_input(self, y: np.ndarray, feature_type: str = 'melspectrogram',
                          fixed_length: int = 128) -> np.ndarray:
        if feature_type == 'melspectrogram':
            features = self.extract_melspectrogram(y)
        elif feature_type == 'mfcc':
            features = self.extract_mfcc(y)
        elif feature_type == 'chroma':
            features = self.extract_chroma(y)
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
        
        if features.shape[1] < fixed_length:
            pad_width = fixed_length - features.shape[1]
            features = np.pad(features, ((0, 0), (0, pad_width)), mode='constant')
        elif features.shape[1] > fixed_length:
            features = features[:, :fixed_length]
        
        features = (features - features.mean()) / (features.std() + 1e-8)
        
        return features


class AudioAugmenter:
    def __init__(self, sample_rate: int = 22050):
        self.sample_rate = sample_rate
    
    def pitch_shift(self, y: np.ndarray, n_steps: float = 2.0) -> np.ndarray:
        return librosa.effects.pitch_shift(y=y, sr=self.sample_rate, n_steps=n_steps)
    
    def time_stretch(self, y: np.ndarray, rate: float = 1.2) -> np.ndarray:
        return librosa.effects.time_stretch(y=y, rate=rate)
    
    def add_noise(self, y: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
        noise = np.random.randn(len(y))
        augmented = y + noise_factor * noise
        return augmented
    
    def change_volume(self, y: np.ndarray, gain_db: float = 3.0) -> np.ndarray:
        gain = 10 ** (gain_db / 20)
        return y * gain
    
    def frequency_mask(self, features: np.ndarray, num_masks: int = 1, 
                       mask_size: int = 10) -> np.ndarray:
        features_masked = features.copy()
        num_freq_bins = features.shape[0]
        
        for _ in range(num_masks):
            mask_start = np.random.randint(0, max(1, num_freq_bins - mask_size))
            features_masked[mask_start:mask_start + mask_size, :] = 0
        
        return features_masked
    
    def time_mask(self, features: np.ndarray, num_masks: int = 1, 
                  mask_size: int = 10) -> np.ndarray:
        features_masked = features.copy()
        num_time_steps = features.shape[1]
        
        for _ in range(num_masks):
            mask_start = np.random.randint(0, max(1, num_time_steps - mask_size))
            features_masked[:, mask_start:mask_start + mask_size] = 0
        
        return features_masked
    
    def augment_audio(self, y: np.ndarray, augmentation_type: str, 
                      **kwargs) -> np.ndarray:
        augmentation_funcs = {
            'pitch_shift': self.pitch_shift,
            'time_stretch': self.time_stretch,
            'add_noise': self.add_noise,
            'change_volume': self.change_volume
        }
        
        if augmentation_type not in augmentation_funcs:
            raise ValueError(f"Unknown augmentation type: {augmentation_type}")
        
        return augmentation_funcs[augmentation_type](y, **kwargs)
    
    def generate_augmented_dataset(self, y: np.ndarray, 
                                   augmentations: List[Dict[str, Any]]) -> List[np.ndarray]:
        augmented_samples = [y]
        
        for aug_config in augmentations:
            aug_type = aug_config.pop('type')
            augmented = self.augment_audio(y, aug_type, **aug_config)
            augmented_samples.append(augmented)
            aug_config['type'] = aug_type
        
        return augmented_samples


def save_audio(y: np.ndarray, file_path: str, sample_rate: int = 22050):
    sf.write(file_path, y, sample_rate)


def audio_to_bytes(y: np.ndarray, sample_rate: int = 22050, 
                   format: str = 'wav') -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, y, sample_rate, format=format)
    buffer.seek(0)
    return buffer.read()
