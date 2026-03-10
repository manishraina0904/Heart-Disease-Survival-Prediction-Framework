"""
Heart Disease Prediction System - Fixed Version
A comprehensive machine learning pipeline for binary classification of heart disease
with advanced preprocessing, class imbalance handling, and model evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, matthews_corrcoef,
    precision_recall_curve, average_precision_score
)
from sklearn.calibration import calibration_curve
from sklearn.pipeline import Pipeline
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
import lightgbm as lgb
import xgboost as xgb
from scipy import stats
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")


class HeartDiseasePredictor:
    """
    Complete heart disease prediction system with advanced ML techniques
    """
    
    def __init__(self, data_path):
        """Initialize the predictor with data path"""
        self.data_path = data_path
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.best_model = None
        self.best_model_inference = None  # Model without SMOTEENN for inference
        self.best_params = None
        self.cv_results = {}
        self.feature_names = None
        
    def load_and_explore_data(self):
        """Load data and perform initial exploration with error handling"""
        print("🔍 Loading and exploring dataset...")
        
        try:
            # Load data with error handling
            self.data = pd.read_csv(self.data_path)
            print(f"Dataset shape: {self.data.shape}")
        except FileNotFoundError:
            print(f"❌ Error: File '{self.data_path}' not found.")
            raise
        except pd.errors.EmptyDataError:
            print(f"❌ Error: File '{self.data_path}' is empty.")
            raise
        except Exception as e:
            print(f"❌ Error loading data: {str(e)}")
            raise
        
        # Basic info
        print("\n📊 Dataset Info:")
        print(self.data.info())
        
        # Check for missing values
        missing_values = self.data.isnull().sum()
        if missing_values.sum() > 0:
            print(f"\n⚠️ Missing values found:\n{missing_values[missing_values > 0]}")
        else:
            print("✅ No missing values found")
        
        # Target distribution
        print("\n🎯 Target Distribution:")
        target_counts = self.data['DEATH_EVENT'].value_counts()
        print(target_counts)
        print(f"Class imbalance ratio: {target_counts[0]/target_counts[1]:.2f}:1")
        
        # Basic statistics
        print("\n📈 Basic Statistics:")
        print(self.data.describe())
        
        return self.data
    
    def preprocess_data(self):
        """Comprehensive data preprocessing"""
        print("\n🔧 Preprocessing data...")
        
        # Separate features and target
        self.X = self.data.drop('DEATH_EVENT', axis=1)
        self.y = self.data['DEATH_EVENT']
        self.feature_names = self.X.columns.tolist()
        
        # Handle categorical variables if any (encode binary variables)
        categorical_columns = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']
        
        # Ensure binary columns are properly encoded
        for col in categorical_columns:
            if col in self.X.columns:
                self.X[col] = self.X[col].astype(int)
        
        print(f"✅ Features prepared: {self.X.shape[1]} features")
        print(f"Feature names: {list(self.X.columns)}")
        
        return self.X, self.y
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        print(f"\n📊 Splitting data (test_size={test_size})...")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, 
            stratify=self.y
        )
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def create_models(self):
        """Create model configurations with consistent random states"""
        print("\n🧠 Creating model configurations...")
        
        # LightGBM - Primary model with fixed parameters
        lgbm_params = {
            'n_estimators': [50, 100, 200],
            'num_leaves': [15, 31, 50],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.05, 0.1, 0.15],
            'min_child_samples': [20, 30, 50],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9],
            'reg_alpha': [0, 0.1],
            'reg_lambda': [0, 0.1]
        }
        
        # XGBoost
        xgb_params = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9],
            'reg_alpha': [0, 0.1],
            'reg_lambda': [0, 0.1]
        }
        
        # Random Forest
        rf_params = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15],
            'min_samples_split': [5, 10, 15],
            'min_samples_leaf': [2, 4, 6],
            'max_features': ['sqrt', 'log2']
        }
        
        self.models = {
            'LightGBM': {
                'model': lgb.LGBMClassifier(
                    random_state=42, 
                    class_weight='balanced',
                    objective='binary',
                    boosting_type='gbdt',
                    verbosity=-1,
                    force_col_wise=True
                ),
                'params': lgbm_params
            },
            'XGBoost': {
                'model': xgb.XGBClassifier(
                    random_state=42, 
                    eval_metric='logloss',
                    verbosity=0
                ),
                'params': xgb_params
            },
            'RandomForest': {
                'model': RandomForestClassifier(
                    random_state=42, 
                    class_weight='balanced',
                    n_jobs=-1
                ),
                'params': rf_params
            }
        }
        
        print(f"✅ Created {len(self.models)} model configurations")
        return self.models
    
    def calculate_gmean(self, y_true, y_pred):
        """Calculate Geometric Mean"""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        return np.sqrt(sensitivity * specificity)
    
    def evaluate_model(self, model, X_train, X_test, y_train, y_test):
        """Comprehensive model evaluation"""
        # Make predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_train_pred),
            'test_accuracy': accuracy_score(y_test, y_test_pred),
            'precision': precision_score(y_test, y_test_pred),
            'recall': recall_score(y_test, y_test_pred),
            'f1': f1_score(y_test, y_test_pred),
            'roc_auc': roc_auc_score(y_test, y_test_proba),
            'pr_auc': average_precision_score(y_test, y_test_proba),
            'gmean': self.calculate_gmean(y_test, y_test_pred),
            'mcc': matthews_corrcoef(y_test, y_test_pred)
        }
        
        # Check for overfitting/underfitting
        accuracy_diff = metrics['train_accuracy'] - metrics['test_accuracy']
        if accuracy_diff > 0.1:
            metrics['overfitting_risk'] = 'High'
        elif accuracy_diff > 0.05:
            metrics['overfitting_risk'] = 'Moderate'
        else:
            metrics['overfitting_risk'] = 'Low'
        
        return metrics, y_test_pred, y_test_proba
    
    def cross_validate_models(self, cv_folds=5):
        """Perform cross-validation with hyperparameter tuning and embedded feature selection"""
        print(f"\n🔁 Performing {cv_folds}-fold cross-validation with hyperparameter tuning...")
        
        cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        self.cv_results = {}
        
        for model_name, model_config in self.models.items():
            print(f"\n🧠 Training {model_name}...")
            
            # Create pipeline with SMOTEENN, scaling, feature selection, and model
            pipeline = ImbPipeline([
                ('smote_enn', SMOTEENN(random_state=42)),
                ('scaler', StandardScaler()),
                ('feature_selection', SelectKBest(f_classif, k=8)),  # Embed feature selection
                ('classifier', model_config['model'])
            ])
            
            # Create parameter grid for pipeline
            param_grid = {}
            for param, values in model_config['params'].items():
                param_grid[f'classifier__{param}'] = values
            
            # Add feature selection parameters
            param_grid['feature_selection__k'] = [6, 8, 10]
            
            # Randomized search with cross-validation
            random_search = RandomizedSearchCV(
                pipeline, param_grid, n_iter=20, cv=cv_strategy,  # Reduced iterations due to added complexity
                scoring='f1', n_jobs=-1, random_state=42, verbose=0
            )
            
            # Fit the model
            random_search.fit(self.X_train, self.y_train)
            
            # Store results
            self.cv_results[model_name] = {
                'best_estimator': random_search.best_estimator_,
                'best_params': random_search.best_params_,
                'best_cv_score': random_search.best_score_,
                'cv_std': random_search.cv_results_['std_test_score'][random_search.best_index_]
            }
            
            print(f"✅ {model_name} - Best CV F1: {random_search.best_score_:.4f} (±{random_search.cv_results_['std_test_score'][random_search.best_index_]:.4f})")
        
        return self.cv_results
    
    def detailed_evaluation(self):
        """Perform detailed evaluation of all models"""
        print("\n📊 Detailed Model Evaluation...")
        
        detailed_results = {}
        all_predictions = {}
        
        for model_name, results in self.cv_results.items():
            print(f"\n🔍 Evaluating {model_name}...")
            
            model = results['best_estimator']
            metrics, y_pred, y_proba = self.evaluate_model(
                model, self.X_train, self.X_test, self.y_train, self.y_test
            )
            
            detailed_results[model_name] = metrics
            all_predictions[model_name] = {'pred': y_pred, 'proba': y_proba}
            
            # Print metrics
            print(f"📈 {model_name} Performance:")
            print(f"  Train Accuracy: {metrics['train_accuracy']:.4f}")
            print(f"  Test Accuracy:  {metrics['test_accuracy']:.4f}")
            print(f"  Precision:      {metrics['precision']:.4f}")
            print(f"  Recall:         {metrics['recall']:.4f}")
            print(f"  F1 Score:       {metrics['f1']:.4f}")
            print(f"  ROC-AUC:        {metrics['roc_auc']:.4f}")
            print(f"  PR-AUC:         {metrics['pr_auc']:.4f}")
            print(f"  G-Mean:         {metrics['gmean']:.4f}")
            print(f"  MCC:            {metrics['mcc']:.4f}")
            print(f"  Overfitting:    {metrics['overfitting_risk']}")
        
        return detailed_results, all_predictions
    
    def statistical_comparison(self, detailed_results):
        """Perform statistical comparison between models"""
        print("\n📈 Statistical Model Comparison...")
        
        # Convert results to DataFrame for easier comparison
        results_df = pd.DataFrame(detailed_results).T
        
        print("🏆 Model Ranking by F1 Score:")
        ranking = results_df.sort_values('f1', ascending=False)
        for i, (model, row) in enumerate(ranking.iterrows(), 1):
            print(f"{i}. {model}: F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}, PR-AUC={row['pr_auc']:.4f}")
        
        # Select best model
        best_model_name = ranking.index[0]
        self.best_model = self.cv_results[best_model_name]['best_estimator']
        self.best_params = self.cv_results[best_model_name]['best_params']
        
        # Create inference model without SMOTEENN
        self.create_inference_model(best_model_name)
        
        print(f"\n🥇 Best Model: {best_model_name}")
        print(f"Best Parameters: {self.best_params}")
        
        return best_model_name, results_df
    
    def create_inference_model(self, best_model_name):
        """Create a model for inference without SMOTEENN"""
        print("\n🔧 Creating inference model without SMOTEENN...")
        
        # Get the best pipeline
        best_pipeline = self.cv_results[best_model_name]['best_estimator']
        
        # Create a new pipeline without SMOTEENN for inference
        inference_pipeline = Pipeline([
            ('scaler', best_pipeline.named_steps['scaler']),
            ('feature_selection', best_pipeline.named_steps['feature_selection']),
            ('classifier', best_pipeline.named_steps['classifier'])
        ])
        
        # Fit the inference pipeline on the resampled data from the original pipeline
        # First, apply SMOTEENN to get resampled data
        smote_enn = SMOTEENN(random_state=42)
        X_resampled, y_resampled = smote_enn.fit_resample(self.X_train, self.y_train)
        
        # Fit the inference pipeline on resampled data
        inference_pipeline.fit(X_resampled, y_resampled)
        
        self.best_model_inference = inference_pipeline
        print("✅ Inference model created successfully")
    
    def plot_advanced_metrics(self, all_predictions):
        """Plot precision-recall curves and calibration plots"""
        print("\n📊 Generating advanced metric plots...")
        
        n_models = len(all_predictions)
        fig, axes = plt.subplots(2, n_models, figsize=(5*n_models, 8))
        if n_models == 1:
            axes = axes.reshape(-1, 1)
        
        for idx, (model_name, preds) in enumerate(all_predictions.items()):
            # Precision-Recall Curve
            precision, recall, _ = precision_recall_curve(self.y_test, preds['proba'])
            pr_auc = average_precision_score(self.y_test, preds['proba'])
            
            axes[0, idx].plot(recall, precision, label=f'PR-AUC = {pr_auc:.3f}')
            axes[0, idx].set_xlabel('Recall')
            axes[0, idx].set_ylabel('Precision')
            axes[0, idx].set_title(f'{model_name}\nPrecision-Recall Curve')
            axes[0, idx].legend()
            axes[0, idx].grid(True)
            
            # Calibration Plot
            try:
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    self.y_test, preds['proba'], n_bins=10, strategy='uniform'
                )
                
                axes[1, idx].plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
                axes[1, idx].plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
                axes[1, idx].set_xlabel('Mean Predicted Probability')
                axes[1, idx].set_ylabel('Fraction of Positives')
                axes[1, idx].set_title(f'{model_name}\nCalibration Plot')
                axes[1, idx].legend()
                axes[1, idx].grid(True)
            except ValueError:
                axes[1, idx].text(0.5, 0.5, 'Not enough data\nfor calibration', 
                                ha='center', va='center', transform=axes[1, idx].transAxes)
                axes[1, idx].set_title(f'{model_name}\nCalibration Plot')
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrices(self, all_predictions):
        """Plot confusion matrices for all models"""
        print("\n📊 Generating confusion matrices...")
        
        n_models = len(all_predictions)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, preds) in enumerate(all_predictions.items()):
            cm = confusion_matrix(self.y_test, preds['pred'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['No Disease', 'Disease'],
                       yticklabels=['No Disease', 'Disease'],
                       ax=axes[idx])
            axes[idx].set_title(f'{model_name}\nConfusion Matrix')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.show()
    
    def shap_analysis(self, model_name=None):
        """Perform SHAP analysis with model-specific explainers - Robust Version"""
        print("\n🔍 SHAP Analysis for Model Interpretability...")
        
        if model_name is None:
            model_name = max(self.cv_results.keys(), 
                           key=lambda x: self.cv_results[x]['best_cv_score'])
        
        # Use the inference model (without SMOTEENN) for SHAP analysis
        if hasattr(self, 'best_model_inference') and self.best_model_inference is not None:
            model = self.best_model_inference
            print(f"Using inference model for SHAP analysis...")
        else:
            # Fallback to manual transformation
            model = self.cv_results[model_name]['best_estimator']
        
        try:
            if hasattr(self, 'best_model_inference') and self.best_model_inference is not None:
                # Use inference model (clean pipeline without SMOTEENN)
                scaler = model.named_steps['scaler']
                feature_selector = model.named_steps['feature_selection']
                classifier = model.named_steps['classifier']
                
                # Transform test data
                X_test_scaled = scaler.transform(self.X_test)
                X_test_selected = feature_selector.transform(X_test_scaled)
                
                # Get feature names
                selected_indices = feature_selector.get_support(indices=True)
                selected_features = [self.X_test.columns[i] for i in selected_indices]
            else:
                # Manual transformation (original approach)
                training_model = self.cv_results[model_name]['best_estimator']
                scaler = training_model.named_steps['scaler']
                feature_selector = training_model.named_steps['feature_selection']
                classifier = training_model.named_steps['classifier']
                
                X_test_scaled = scaler.transform(self.X_test)
                X_test_selected = feature_selector.transform(X_test_scaled)
                
                selected_indices = feature_selector.get_support(indices=True)
                selected_features = [self.X_test.columns[i] for i in selected_indices]
            
            print(f"Selected features for SHAP: {selected_features}")
            
            # Choose SHAP explainer
            if isinstance(classifier, (lgb.LGBMClassifier, xgb.XGBClassifier, RandomForestClassifier)):
                print(f"Using TreeExplainer for {model_name}...")
                explainer = shap.TreeExplainer(classifier)
                shap_values = explainer.shap_values(X_test_selected)
                
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]
            else:
                print(f"Using KernelExplainer for {model_name}...")
                X_train_scaled = scaler.transform(self.X_train)
                X_train_selected = feature_selector.transform(X_train_scaled)
                background = shap.sample(X_train_selected, 100)
                
                explainer = shap.KernelExplainer(classifier.predict_proba, background)
                shap_values = explainer.shap_values(X_test_selected)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]
            
            # Plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_test_selected, 
                             feature_names=selected_features, show=False)
            plt.title(f'SHAP Feature Importance - {model_name}')
            plt.tight_layout()
            plt.show()
            
            return shap_values
            
        except Exception as e:
            print(f"⚠️ SHAP analysis failed: {str(e)}")
            print("Continuing without SHAP analysis...")
            return None
    
    def generate_classification_report(self, all_predictions):
        """Generate detailed classification reports"""
        print("\n📋 Classification Reports:")
        
        for model_name, preds in all_predictions.items():
            print(f"\n{model_name} Classification Report:")
            print("="*50)
            print(classification_report(self.y_test, preds['pred'], 
                                      target_names=['No Disease', 'Disease']))
    
    def run_complete_pipeline(self):
        """Run the complete machine learning pipeline"""
        print("🚀 Starting Heart Disease Prediction Pipeline...")
        print("="*60)
        
        # 1. Load and explore data
        self.load_and_explore_data()
        
        # 2. Preprocess data
        self.preprocess_data()
        
        # 3. Split data
        self.split_data()
        
        # 4. Create models
        self.create_models()
        
        # 5. Cross-validation with hyperparameter tuning (includes embedded feature selection)
        self.cross_validate_models()
        
        # 6. Detailed evaluation
        detailed_results, all_predictions = self.detailed_evaluation()
        
        # 7. Statistical comparison
        best_model_name, results_df = self.statistical_comparison(detailed_results)
        
        # 8. Visualizations
        self.plot_confusion_matrices(all_predictions)
        self.plot_advanced_metrics(all_predictions)
        
        # 9. SHAP analysis
        shap_values = self.shap_analysis(best_model_name)
        
        # 10. Classification reports
        self.generate_classification_report(all_predictions)
        
        # 11. Final summary
        print("\n" + "="*60)
        print("🎉 PIPELINE COMPLETE - SUMMARY")
        print("="*60)
        print(f"✅ Dataset: {self.data.shape[0]} samples")
        print(f"🥇 Best Model: {best_model_name}")
        print(f"📊 Best F1 Score: {detailed_results[best_model_name]['f1']:.4f}")
        print(f"📈 Best ROC-AUC: {detailed_results[best_model_name]['roc_auc']:.4f}")
        print(f"📈 Best PR-AUC: {detailed_results[best_model_name]['pr_auc']:.4f}")
        print(f"⚖️ Overfitting Risk: {detailed_results[best_model_name]['overfitting_risk']}")
        
        return {
            'best_model': self.best_model,
            'best_model_inference': self.best_model_inference,
            'best_model_name': best_model_name,
            'best_params': self.best_params,
            'detailed_results': detailed_results,
            'shap_values': shap_values
        }


def main():
    """Main function to run the heart disease prediction pipeline"""
    
    # Initialize the predictor
    predictor = HeartDiseasePredictor('dataset/heart.csv')
    
    # Run the complete pipeline
    results = predictor.run_complete_pipeline()
    
    # Save both models
    print("\n💾 Saving models...")
    
    # Save training model (with SMOTEENN)
    joblib.dump(results['best_model'], 'best_heart_disease_model_training.pkl')
    print("✅ Training model saved as 'best_heart_disease_model_training.pkl'")
    
    # Save inference model (without SMOTEENN)
    joblib.dump(results['best_model_inference'], 'best_heart_disease_model_inference.pkl')
    print("✅ Inference model saved as 'best_heart_disease_model_inference.pkl'")
    
    return results


if __name__ == "__main__":
    # Run the main pipeline
    results = main()
