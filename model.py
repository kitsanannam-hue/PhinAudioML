import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split, StratifiedKFold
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


class HyperparameterTuner:
    def __init__(self, input_shape: Tuple[int, int, int], num_classes: int,
                 class_names: List[str] = None):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.class_names = class_names
        self.results = []
    
    def generate_param_grid(self, param_ranges: Dict[str, List]) -> List[Dict]:
        import itertools
        keys = param_ranges.keys()
        values = param_ranges.values()
        combinations = list(itertools.product(*values))
        return [dict(zip(keys, combo)) for combo in combinations]
    
    def run_grid_search(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray,
                        param_grid: Dict[str, List],
                        epochs: int = 30,
                        progress_callback=None) -> List[Dict[str, Any]]:
        param_combinations = self.generate_param_grid(param_grid)
        self.results = []
        
        for i, params in enumerate(param_combinations):
            if progress_callback:
                progress_callback(i, len(param_combinations), params)
            
            try:
                model = PhinCNNClassifier(
                    input_shape=self.input_shape,
                    num_classes=self.num_classes,
                    model_type=params.get('model_type', 'cnn')
                )
                model.class_names = self.class_names
                model.build_model()
                model.compile_model(learning_rate=params.get('learning_rate', 0.001))
                
                history = model.train(
                    X_train, y_train,
                    X_val, y_val,
                    epochs=epochs,
                    batch_size=params.get('batch_size', 32),
                    early_stopping_patience=5,
                    reduce_lr_patience=3
                )
                
                results = model.evaluate(X_val, y_val)
                
                result_entry = {
                    'params': params,
                    'accuracy': results['accuracy'],
                    'f1_score': results['f1_score'],
                    'loss': results['loss'],
                    'epochs_trained': len(history.get('loss', [])),
                    'history': history
                }
                self.results.append(result_entry)
                
            except Exception as e:
                self.results.append({
                    'params': params,
                    'error': str(e),
                    'accuracy': 0,
                    'f1_score': 0
                })
        
        self.results.sort(key=lambda x: x.get('accuracy', 0), reverse=True)
        return self.results
    
    def get_best_params(self) -> Optional[Dict]:
        if not self.results:
            return None
        return self.results[0]['params']
    
    def get_results_dataframe(self):
        import pandas as pd
        rows = []
        for r in self.results:
            row = r['params'].copy()
            row['accuracy'] = r.get('accuracy', 0)
            row['f1_score'] = r.get('f1_score', 0)
            row['loss'] = r.get('loss', 0)
            row['epochs'] = r.get('epochs_trained', 0)
            if 'error' in r:
                row['error'] = r['error']
            rows.append(row)
        return pd.DataFrame(rows)


class CrossValidator:
    def __init__(self, n_splits: int = 5, random_state: int = 42):
        self.n_splits = n_splits
        self.random_state = random_state
        self.fold_results = []
    
    def run_kfold(self, X: np.ndarray, y: np.ndarray,
                  model_config: Dict[str, Any],
                  epochs: int = 50,
                  batch_size: int = 32,
                  progress_callback=None) -> Dict[str, Any]:
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, 
                              random_state=self.random_state)
        
        self.fold_results = []
        all_accuracies = []
        all_f1_scores = []
        all_losses = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            if progress_callback:
                progress_callback(fold, self.n_splits)
            
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]
            
            try:
                model = PhinCNNClassifier(
                    input_shape=X.shape[1:],
                    num_classes=len(np.unique(y)),
                    model_type=model_config.get('model_type', 'cnn')
                )
                model.class_names = model_config.get('class_names')
                model.build_model()
                model.compile_model(learning_rate=model_config.get('learning_rate', 0.001))
                
                history = model.train(
                    X_train_fold, y_train_fold,
                    X_val_fold, y_val_fold,
                    epochs=epochs,
                    batch_size=batch_size,
                    early_stopping_patience=10,
                    reduce_lr_patience=5
                )
                
                results = model.evaluate(X_val_fold, y_val_fold)
                
                fold_result = {
                    'fold': fold + 1,
                    'accuracy': results['accuracy'],
                    'f1_score': results['f1_score'],
                    'loss': results['loss'],
                    'epochs_trained': len(history.get('loss', [])),
                    'history': history
                }
                
                self.fold_results.append(fold_result)
                all_accuracies.append(results['accuracy'])
                all_f1_scores.append(results['f1_score'])
                all_losses.append(results['loss'])
                
            except Exception as e:
                self.fold_results.append({
                    'fold': fold + 1,
                    'error': str(e),
                    'accuracy': 0,
                    'f1_score': 0,
                    'loss': 0
                })
        
        return {
            'fold_results': self.fold_results,
            'mean_accuracy': float(np.mean(all_accuracies)) if all_accuracies else 0,
            'std_accuracy': float(np.std(all_accuracies)) if all_accuracies else 0,
            'mean_f1': float(np.mean(all_f1_scores)) if all_f1_scores else 0,
            'std_f1': float(np.std(all_f1_scores)) if all_f1_scores else 0,
            'mean_loss': float(np.mean(all_losses)) if all_losses else 0,
            'std_loss': float(np.std(all_losses)) if all_losses else 0
        }


class ModelVersionManager:
    def __init__(self, models_dir: str = 'models', checkpoints_dir: str = 'checkpoints'):
        self.models_dir = models_dir
        self.checkpoints_dir = checkpoints_dir
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(checkpoints_dir, exist_ok=True)
        self.version_file = os.path.join(models_dir, 'versions.json')
        self._load_versions()
    
    def _load_versions(self):
        if os.path.exists(self.version_file):
            with open(self.version_file, 'r') as f:
                self.versions = json.load(f)
        else:
            self.versions = {'models': [], 'next_version': 1}
    
    def _save_versions(self):
        with open(self.version_file, 'w') as f:
            json.dump(self.versions, f, indent=2, default=str)
    
    def save_version(self, model: PhinCNNClassifier, 
                     config: Dict[str, Any],
                     results: Dict[str, Any],
                     name: str = None) -> str:
        version = self.versions['next_version']
        self.versions['next_version'] += 1
        
        version_name = name or f"v{version}"
        model_filename = f"phin_model_{version_name}.keras"
        model_path = os.path.join(self.models_dir, model_filename)
        
        model.save_model(model_path)
        
        version_info = {
            'version': version,
            'name': version_name,
            'model_path': model_path,
            'model_type': model.model_type,
            'input_shape': list(model.input_shape) if model.input_shape else None,
            'num_classes': model.num_classes,
            'class_names': model.class_names,
            'config': config,
            'results': {
                'accuracy': results.get('accuracy'),
                'f1_score': results.get('f1_score'),
                'loss': results.get('loss')
            },
            'created_at': datetime.now().isoformat()
        }
        
        self.versions['models'].append(version_info)
        self._save_versions()
        
        return model_path
    
    def list_versions(self) -> List[Dict[str, Any]]:
        return sorted(self.versions['models'], 
                     key=lambda x: x['version'], reverse=True)
    
    def get_version(self, version: int) -> Optional[Dict[str, Any]]:
        for v in self.versions['models']:
            if v['version'] == version:
                return v
        return None
    
    def get_best_version(self, metric: str = 'accuracy') -> Optional[Dict[str, Any]]:
        if not self.versions['models']:
            return None
        return max(self.versions['models'], 
                  key=lambda x: x['results'].get(metric, 0))
    
    def load_version(self, version: int) -> Optional[PhinCNNClassifier]:
        version_info = self.get_version(version)
        if not version_info:
            return None
        
        model = PhinCNNClassifier(
            input_shape=tuple(version_info['input_shape']) if version_info['input_shape'] else (128, 128, 1),
            num_classes=version_info['num_classes'],
            model_type=version_info['model_type']
        )
        model.load_model(version_info['model_path'])
        model.class_names = version_info['class_names']
        return model
    
    def create_checkpoint(self, model: PhinCNNClassifier,
                          epoch: int, metrics: Dict[str, float]) -> str:
        checkpoint_name = f"checkpoint_epoch_{epoch}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.keras"
        checkpoint_path = os.path.join(self.checkpoints_dir, checkpoint_name)
        model.save_model(checkpoint_path)
        
        checkpoint_info = {
            'path': checkpoint_path,
            'epoch': epoch,
            'metrics': metrics,
            'created_at': datetime.now().isoformat()
        }
        
        info_path = checkpoint_path.replace('.keras', '_info.json')
        with open(info_path, 'w') as f:
            json.dump(checkpoint_info, f, indent=2)
        
        return checkpoint_path
    
    def list_checkpoints(self) -> List[Dict[str, Any]]:
        checkpoints = []
        for filename in os.listdir(self.checkpoints_dir):
            if filename.endswith('_info.json'):
                info_path = os.path.join(self.checkpoints_dir, filename)
                with open(info_path, 'r') as f:
                    checkpoints.append(json.load(f))
        return sorted(checkpoints, key=lambda x: x['epoch'], reverse=True)


class ModelReportGenerator:
    def __init__(self):
        self.report_data = {}
    
    def generate_report(self, model: PhinCNNClassifier,
                        results: Dict[str, Any],
                        history: Dict[str, List],
                        config: Dict[str, Any],
                        cv_results: Dict[str, Any] = None) -> Dict[str, Any]:
        
        self.report_data = {
            'generated_at': datetime.now().isoformat(),
            'model_info': {
                'type': model.model_type,
                'input_shape': list(model.input_shape) if model.input_shape else None,
                'num_classes': model.num_classes,
                'class_names': model.class_names
            },
            'training_config': config,
            'performance': {
                'accuracy': results.get('accuracy'),
                'f1_score': results.get('f1_score'),
                'loss': results.get('loss'),
                'confusion_matrix': results.get('confusion_matrix'),
                'classification_report': results.get('classification_report')
            },
            'training_history': {
                'epochs_trained': len(history.get('loss', [])),
                'final_train_loss': history.get('loss', [0])[-1] if history.get('loss') else None,
                'final_val_loss': history.get('val_loss', [0])[-1] if history.get('val_loss') else None,
                'best_val_accuracy': max(history.get('val_accuracy', history.get('val_sparse_categorical_accuracy', [0]))) if history.get('val_accuracy') or history.get('val_sparse_categorical_accuracy') else None
            }
        }
        
        if cv_results:
            self.report_data['cross_validation'] = {
                'n_folds': len(cv_results.get('fold_results', [])),
                'mean_accuracy': cv_results.get('mean_accuracy'),
                'std_accuracy': cv_results.get('std_accuracy'),
                'mean_f1': cv_results.get('mean_f1'),
                'std_f1': cv_results.get('std_f1')
            }
        
        self.report_data['recommendations'] = self._generate_recommendations(
            results, history, config, cv_results
        )
        
        return self.report_data
    
    def _generate_recommendations(self, results: Dict, history: Dict,
                                   config: Dict, cv_results: Dict = None) -> List[str]:
        recommendations = []
        
        accuracy = results.get('accuracy', 0)
        if accuracy < 0.7:
            recommendations.append("Model accuracy is below 70%. Consider: collecting more training data, trying data augmentation, or using a more complex architecture (CRNN).")
        elif accuracy < 0.85:
            recommendations.append("Model shows moderate performance. Consider: fine-tuning hyperparameters, adding more training epochs, or trying ensemble methods.")
        else:
            recommendations.append("Model shows good performance. Consider: deploying the model or testing on additional unseen data.")
        
        if history.get('loss') and history.get('val_loss'):
            train_loss = history['loss'][-1]
            val_loss = history['val_loss'][-1]
            if val_loss > train_loss * 1.5:
                recommendations.append("Validation loss is significantly higher than training loss, indicating overfitting. Consider: adding dropout, reducing model complexity, or using data augmentation.")
        
        if cv_results:
            std_accuracy = cv_results.get('std_accuracy', 0)
            if std_accuracy > 0.1:
                recommendations.append(f"High variance in cross-validation (std: {std_accuracy:.3f}). Model performance may be inconsistent. Consider: increasing training data or using ensemble methods.")
        
        epochs_trained = len(history.get('loss', []))
        max_epochs = config.get('epochs', 50)
        if epochs_trained < max_epochs * 0.5:
            recommendations.append(f"Training stopped early at epoch {epochs_trained}/{max_epochs}. The model may have converged quickly or hit a plateau.")
        
        if config.get('model_type') == 'cnn':
            recommendations.append("Current model uses CNN architecture. For sequential audio patterns, consider trying CRNN which may capture temporal dependencies better.")
        
        return recommendations
    
    def export_json(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(self.report_data, f, indent=2, default=str)
        return filepath
    
    def export_markdown(self, filepath: str) -> str:
        md = f"# PhinAudioTrainer Model Report\n\n"
        md += f"Generated: {self.report_data.get('generated_at', 'N/A')}\n\n"
        
        md += "## Model Information\n\n"
        model_info = self.report_data.get('model_info', {})
        md += f"- **Architecture**: {model_info.get('type', 'N/A').upper()}\n"
        md += f"- **Input Shape**: {model_info.get('input_shape', 'N/A')}\n"
        md += f"- **Number of Classes**: {model_info.get('num_classes', 'N/A')}\n"
        md += f"- **Class Names**: {', '.join(model_info.get('class_names', []))}\n\n"
        
        md += "## Performance Metrics\n\n"
        perf = self.report_data.get('performance', {})
        md += f"- **Accuracy**: {perf.get('accuracy', 0)*100:.2f}%\n"
        md += f"- **F1 Score**: {perf.get('f1_score', 0):.4f}\n"
        md += f"- **Loss**: {perf.get('loss', 0):.4f}\n\n"
        
        md += "## Training Details\n\n"
        train_hist = self.report_data.get('training_history', {})
        md += f"- **Epochs Trained**: {train_hist.get('epochs_trained', 'N/A')}\n"
        md += f"- **Final Training Loss**: {train_hist.get('final_train_loss', 'N/A')}\n"
        md += f"- **Final Validation Loss**: {train_hist.get('final_val_loss', 'N/A')}\n\n"
        
        if 'cross_validation' in self.report_data:
            md += "## Cross-Validation Results\n\n"
            cv = self.report_data['cross_validation']
            md += f"- **Number of Folds**: {cv.get('n_folds', 'N/A')}\n"
            md += f"- **Mean Accuracy**: {cv.get('mean_accuracy', 0)*100:.2f}% (+/- {cv.get('std_accuracy', 0)*100:.2f}%)\n"
            md += f"- **Mean F1 Score**: {cv.get('mean_f1', 0):.4f} (+/- {cv.get('std_f1', 0):.4f})\n\n"
        
        md += "## Recommendations\n\n"
        for rec in self.report_data.get('recommendations', []):
            md += f"- {rec}\n"
        
        with open(filepath, 'w') as f:
            f.write(md)
        
        return filepath
