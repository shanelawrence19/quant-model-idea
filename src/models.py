"""Model training and prediction module"""
import pandas as pd
import numpy as np
import pickle
import logging
from typing import Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and manage trading models"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
    
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> dict:
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training {self.config.model_type} model...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Create and train model
        if self.config.model_type == "xgboost":
            self.model = self._train_xgboost(X_train_scaled, y_train, X_val, y_val)
        elif self.config.model_type == "lightgbm":
            self.model = self._train_lightgbm(X_train_scaled, y_train, X_val, y_val)
        elif self.config.model_type == "ridge":
            self.model = self._train_ridge(X_train_scaled, y_train)
        elif self.config.model_type == "random_forest":
            self.model = self._train_random_forest(X_train_scaled, y_train)
        elif self.config.model_type == "stacking":
            self.model = self._train_stacking(X_train_scaled, y_train, X_val, y_val)
        elif self.config.model_type == "voting":
            self.model = self._train_voting(X_train_scaled, y_train, X_val, y_val)
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train_scaled)
        train_accuracy = (train_pred == y_train).mean()
        
        metrics = {"train_accuracy": train_accuracy}
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_pred = self.model.predict(X_val_scaled)
            val_accuracy = (val_pred == y_val).mean()
            metrics["val_accuracy"] = val_accuracy
            logger.info(f"Train Accuracy: {train_accuracy:.4f}, Val Accuracy: {val_accuracy:.4f}")
        else:
            logger.info(f"Train Accuracy: {train_accuracy:.4f}")
        
        return metrics
    
    def _train_xgboost(self, X_train, y_train, X_val=None, y_val=None):
        """Train XGBoost model"""
        model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.config.random_state,
            verbosity=0
        )
        
        if X_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                verbose=False
            )
        else:
            model.fit(X_train, y_train)
        
        return model
    
    def _train_lightgbm(self, X_train, y_train, X_val=None, y_val=None):
        """Train LightGBM model"""
        model = LGBMClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=self.config.random_state,
            verbosity=-1
        )
        
        if X_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                verbose=-1
            )
        else:
            model.fit(X_train, y_train)
        
        return model
    
    def _train_ridge(self, X_train, y_train):
        """Train Ridge regression model"""
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        return model
    
    def _train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=self.config.random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        return model
    
    def _train_stacking(self, X_train, y_train, X_val=None, y_val=None):
        """Train Stacking Ensemble (XGBoost + LightGBM base learners, Logistic Regression meta-learner)"""
        # Define base learners
        base_learners = [
            ('xgboost', XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.config.random_state,
                verbosity=0
            )),
            ('lightgbm', LGBMClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=self.config.random_state,
                verbosity=-1
            ))
        ]
        
        # Meta-learner: Logistic Regression to combine base learners
        meta_learner = LogisticRegression(max_iter=1000, random_state=self.config.random_state)
        
        # Create stacking classifier
        model = StackingClassifier(
            estimators=base_learners,
            final_estimator=meta_learner,
            cv=5
        )
        
        model.fit(X_train, y_train)
        return model
    
    def _train_voting(self, X_train, y_train, X_val=None, y_val=None):
        """Train Voting Ensemble (XGBoost, LightGBM, and Logistic Regression)"""
        # Create ensemble of diverse models
        ensemble = VotingClassifier(
            estimators=[
                ('xgboost', XGBClassifier(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.config.random_state,
                    verbosity=0
                )),
                ('lightgbm', LGBMClassifier(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=self.config.random_state,
                    verbosity=-1
                )),
                ('logistic', LogisticRegression(
                    max_iter=1000,
                    random_state=self.config.random_state
                ))
            ],
            voting='soft'  # Use probability estimates for better predictions
        )
        
        ensemble.fit(X_train, y_train)
        return ensemble
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Features to predict on
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        
        if hasattr(self.model, 'predict_proba'):
            # Return probability of positive class for better signals
            return self.model.predict_proba(X_scaled)[:, 1]
        else:
            return self.model.predict(X_scaled)
    
    def predict_single(self, X: np.ndarray) -> float:
        """
        Make prediction for a single sample
        
        Args:
            X: Single feature vector
            
        Returns:
            Prediction probability
        """
        X_reshaped = X.reshape(1, -1)
        return self.predict(X_reshaped)[0]
    
    def save(self):
        """Save model and scaler to disk"""
        if self.model is None:
            raise ValueError("No model to save")
        
        model_path = self.config.get_model_path()
        model_path.parent.mkdir(exist_ok=True)
        
        with open(model_path, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler}, f)
        
        logger.info(f"Model saved to {model_path}")
    
    def load(self):
        """Load model and scaler from disk"""
        model_path = self.config.get_model_path()
        
        if not model_path.exists():
            raise ValueError(f"Model not found at {model_path}")
        
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
        
        logger.info(f"Model loaded from {model_path}")
    
    def get_feature_importance(self) -> dict:
        """Get feature importance if available"""
        if self.model is None:
            return {}
        
        if hasattr(self.model, 'feature_importances_'):
            return dict(enumerate(self.model.feature_importances_))
        else:
            return {}


class EnsembleTrainer:
    """Train and manage ensemble of multiple models"""
    
    def __init__(self, config):
        self.config = config
        self.models = {}  # Store xgb, lgb, rf models
        self.scaler = StandardScaler()
        self.feature_columns = None
    
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> dict:
        """
        Train ensemble of models
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            
        Returns:
            Dictionary with ensemble metrics
        """
        logger.info("Training ensemble of 3 models (XGBoost, LightGBM, Random Forest)...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train XGBoost
        logger.info("  1/3 Training XGBoost...")
        xgb_model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.config.random_state,
            verbose=0
        )
        xgb_model.fit(X_train_scaled, y_train)
        self.models['xgboost'] = xgb_model
        
        # Train LightGBM
        logger.info("  2/3 Training LightGBM...")
        lgb_model = LGBMClassifier(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.1,
            num_leaves=31,
            random_state=self.config.random_state,
            verbose=-1
        )
        lgb_model.fit(X_train_scaled, y_train)
        self.models['lightgbm'] = lgb_model
        
        # Train Random Forest
        logger.info("  3/3 Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.config.random_state,
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)
        self.models['random_forest'] = rf_model
        
        logger.info("Ensemble training complete")
        
        # Calculate metrics
        ensemble_preds = self.predict(X_train)
        ensemble_binary = (ensemble_preds > 0.5).astype(int)
        ensemble_accuracy = (ensemble_binary == y_train).mean()
        
        metrics = {"ensemble_accuracy": ensemble_accuracy}
        
        # Individual model accuracies
        for name, model in self.models.items():
            pred = model.predict(X_train_scaled)
            acc = (pred == y_train).mean()
            metrics[f"{name}_accuracy"] = acc
            logger.info(f"  {name}: {acc:.4f}")
        
        logger.info(f"  Ensemble: {ensemble_accuracy:.4f}")
        
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            val_preds = self.predict(X_val)
            val_binary = (val_preds > 0.5).astype(int)
            val_accuracy = (val_binary == y_val).mean()
            metrics["val_ensemble_accuracy"] = val_accuracy
            logger.info(f"Val Ensemble Accuracy: {val_accuracy:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make ensemble predictions by averaging probabilities
        
        Args:
            X: Features to predict on
            
        Returns:
            Ensemble predictions (averaged probabilities)
        """
        if not self.models:
            raise ValueError("Models not trained yet. Call train() first.")
        
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from all models
        predictions = []
        for model in self.models.values():
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X_scaled)[:, 1]
            else:
                proba = model.predict(X_scaled)
            predictions.append(proba)
        
        # Average the predictions
        ensemble_pred = np.mean(predictions, axis=0)
        return ensemble_pred
    
    def predict_single(self, X: np.ndarray) -> float:
        """
        Make ensemble prediction for a single sample
        
        Args:
            X: Single feature vector
            
        Returns:
            Ensemble prediction probability
        """
        X_reshaped = X.reshape(1, -1)
        return self.predict(X_reshaped)[0]
    
    def save(self):
        """Save all models and scaler to disk"""
        if not self.models:
            raise ValueError("No models to save")
        
        model_dir = self.config.get_model_path().parent
        model_dir.mkdir(exist_ok=True)
        
        # Save each model separately
        for name, model in self.models.items():
            model_path = model_dir / f"ensemble_{name}.pkl"
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Saved {name} to {model_path}")
        
        # Save scaler
        scaler_path = model_dir / "ensemble_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        logger.info(f"Ensemble models saved to {model_dir}")
    
    def load(self):
        """Load all models and scaler from disk"""
        model_dir = self.config.get_model_path().parent
        
        model_names = ['xgboost', 'lightgbm', 'random_forest']
        
        for name in model_names:
            model_path = model_dir / f"ensemble_{name}.pkl"
            if not model_path.exists():
                raise ValueError(f"Model not found at {model_path}")
            
            with open(model_path, 'rb') as f:
                self.models[name] = pickle.load(f)
            logger.info(f"Loaded {name} from {model_path}")
        
        # Load scaler
        scaler_path = model_dir / "ensemble_scaler.pkl"
        if scaler_path.exists():
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            logger.info(f"Loaded scaler from {scaler_path}")
    
    def get_feature_importance(self) -> dict:
        """Get average feature importance across ensemble"""
        if not self.models:
            return {}
        
        importances = []
        
        for model in self.models.values():
            if hasattr(model, 'feature_importances_'):
                importances.append(model.feature_importances_)
        
        if importances:
            avg_importance = np.mean(importances, axis=0)
            return dict(enumerate(avg_importance))
        else:
            return {}
