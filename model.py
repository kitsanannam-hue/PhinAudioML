import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score
from typing import Tuple, List, Dict, Any, Optional
import json
import os
from datetime import datetime


class PhinCNNClassifier:
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int,
                 model_type: str = 'cnn'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.model = None
        self.history = None
        self.class_names = None
    
    def build_cnn_model(self) -> keras.Model:
        model = models.Sequential([
            layers.Input(shape=self.input_shape),
            
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_crnn_model(self) -> keras.Model:
        inputs = layers.Input(shape=self.input_shape)
        
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)
        
        freq_dim = x.shape[1]
        time_dim = x.shape[2]
        channels = x.shape[3]
        
        x = layers.Reshape((time_dim, freq_dim * channels))(x)
        
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def build_model(self):
        if self.model_type == 'cnn':
            self.model = self.build_cnn_model()
        elif self.model_type == 'crnn':
            self.model = self.build_crnn_model()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self.model
    
    def compile_model(self, learning_rate: float = 0.001):
        if self.model is None:
            self.build_model()
        
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 50, batch_size: int = 32,
              early_stopping_patience: int = 10,
              reduce_lr_patience: int = 5,
              progress_callback = None) -> Dict[str, Any]:
        
        if self.model is None:
            self.compile_model()
        
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=early_stopping_patience,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        if progress_callback:
            callback_list.append(progress_callback)
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=1
        )
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        y_pred = self.predict(X_test)
        
        cm = confusion_matrix(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        if self.class_names:
            report = classification_report(y_test, y_pred, 
                                          target_names=self.class_names,
                                          output_dict=True)
        else:
            report = classification_report(y_test, y_pred, output_dict=True)
        
        return {
            'loss': float(loss),
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }
    
    def save_model(self, path: str):
        if self.model is None:
            raise ValueError("No model to save")
        
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        self.model.save(path)
        
        metadata = {
            'input_shape': self.input_shape,
            'num_classes': self.num_classes,
            'model_type': self.model_type,
            'class_names': self.class_names,
            'saved_at': datetime.now().isoformat()
        }
        
        metadata_path = path.replace('.keras', '_metadata.json').replace('.h5', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def load_model(self, path: str):
        self.model = keras.models.load_model(path)
        
        metadata_path = path.replace('.keras', '_metadata.json').replace('.h5', '_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.class_names = metadata.get('class_names')
    
    def get_model_summary(self) -> str:
        if self.model is None:
            self.build_model()
        
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return '\n'.join(summary_list)


class TrainingCallback(callbacks.Callback):
    def __init__(self, progress_container=None, progress_bar=None, 
                 status_text=None, metrics_container=None):
        super().__init__()
        self.progress_container = progress_container
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.metrics_container = metrics_container
        self.epoch_logs = []
    
    def on_epoch_end(self, epoch, logs=None):
        self.epoch_logs.append(logs.copy() if logs else {})
        
        if self.progress_bar is not None:
            try:
                progress = (epoch + 1) / self.params.get('epochs', 1)
                self.progress_bar.progress(progress)
            except:
                pass
        
        if self.status_text is not None:
            try:
                status = f"Epoch {epoch + 1}: "
                status += f"Loss: {logs.get('loss', 0):.4f}, "
                status += f"Acc: {logs.get('accuracy', 0):.4f}"
                if 'val_loss' in logs:
                    status += f" | Val Loss: {logs['val_loss']:.4f}, "
                    status += f"Val Acc: {logs['val_accuracy']:.4f}"
                self.status_text.text(status)
            except:
                pass


class ExperimentTracker:
    def __init__(self, experiment_dir: str = 'experiments'):
        self.experiment_dir = experiment_dir
        os.makedirs(experiment_dir, exist_ok=True)
        self.experiments = []
    
    def log_experiment(self, name: str, config: Dict[str, Any], 
                       results: Dict[str, Any], history: Dict[str, List] = None):
        experiment = {
            'name': name,
            'timestamp': datetime.now().isoformat(),
            'config': config,
            'results': results,
            'history': history
        }
        
        self.experiments.append(experiment)
        
        filename = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(self.experiment_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(experiment, f, indent=2, default=str)
        
        return filepath
    
    def load_experiments(self) -> List[Dict[str, Any]]:
        experiments = []
        
        for filename in os.listdir(self.experiment_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.experiment_dir, filename)
                with open(filepath, 'r') as f:
                    experiment = json.load(f)
                    experiments.append(experiment)
        
        experiments.sort(key=lambda x: x['timestamp'], reverse=True)
        return experiments
    
    def get_best_experiment(self, metric: str = 'accuracy') -> Optional[Dict[str, Any]]:
        experiments = self.load_experiments()
        
        if not experiments:
            return None
        
        best = max(experiments, key=lambda x: x['results'].get(metric, 0))
        return best


def prepare_dataset(features: List[np.ndarray], labels: List[int],
                    test_size: float = 0.2, val_size: float = 0.1,
                    random_state: int = 42) -> Tuple[np.ndarray, ...]:
    X = np.array(features)
    y = np.array(labels)
    
    if len(X.shape) == 3:
        X = X[..., np.newaxis]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    if val_size > 0:
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_ratio, 
            random_state=random_state, stratify=y_train
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    return X_train, X_test, y_train, y_test
