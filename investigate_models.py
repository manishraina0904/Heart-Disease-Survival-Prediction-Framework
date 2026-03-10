"""
Heart Disease Prediction System - Enhanced Investigation Version
Complete ML pipeline with data leakage detection and model diversity analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, chi2, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, matthews_corrcoef,
    precision_recall_curve, average_precision_score
)
from sklearn.calibration import calibration_curve  # Move this to separate import
from sklearn.pipeline import Pipeline
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import ADASYN, BorderlineSMOTE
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


class EnhancedHeartDiseasePredictor:
    """
    Enhanced heart disease prediction system with investigation capabilities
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
        self.diverse_models = {}
        self.best_model = None
        self.best_model_inference = None
        self.best_params = None
        self.cv_results = {}
        self.diverse_cv_results = {}
        self.feature_names = None
        
    def load_and_explore_data(self):
        """Load data and perform initial exploration with error handling"""
        print("🔍 Loading and exploring dataset...")
        
        try:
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
        
        # Handle categorical variables
        categorical_columns = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']
        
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
    
    def investigate_data_leakage(self):
        """Check for potential data leakage issues"""
        print("\n🔍 INVESTIGATING POTENTIAL DATA LEAKAGE...")
        print("=" * 60)
        
        # 1. Check feature correlations
        print("\n1️⃣ Checking Feature Correlations:")
        correlation_matrix = self.X.corr()
        high_corr = np.where(np.abs(correlation_matrix) > 0.8)
        high_corr_pairs = [(correlation_matrix.index[x], correlation_matrix.columns[y], correlation_matrix.iloc[x, y]) 
                           for x, y in zip(*high_corr) if x != y and x < y]
        
        if high_corr_pairs:
            print("⚠️ High correlations found (>0.8):")
            for feat1, feat2, corr in high_corr_pairs:
                print(f"  {feat1} <-> {feat2}: {corr:.3f}")
        else:
            print("✅ No concerning high correlations found")
        
        # 2. Check target leakage
        print("\n2️⃣ Checking for Target Leakage:")
        target_correlations = self.X.corrwith(self.y).abs().sort_values(ascending=False)
        suspicious_features = target_correlations[target_correlations > 0.7]
        
        if len(suspicious_features) > 0:
            print("⚠️ Features with suspiciously high target correlation (>0.7):")
            for feat, corr in suspicious_features.items():
                print(f"  {feat}: {corr:.3f}")
        else:
            print("✅ No suspicious target correlations found")
        
        # 3. Check data distributions
        print("\n3️⃣ Checking Data Distributions:")
        for col in self.X.columns:
            train_std = self.X_train[col].std()
            test_std = self.X_test[col].std()
            if abs(train_std - test_std) / train_std > 0.5:  # 50% difference
                print(f"⚠️ Large distribution difference in {col}: train_std={train_std:.3f}, test_std={test_std:.3f}")
        
        print("✅ Data leakage investigation complete")
        return high_corr_pairs, suspicious_features
    
    def analyze_prediction_agreement(self):
        """Analyze how similar model predictions are"""
        print("\n🔍 ANALYZING PREDICTION AGREEMENT...")
        print("=" * 60)
        
        if not hasattr(self, 'cv_results') or len(self.cv_results) == 0:
            print("⚠️ No models trained yet. Run cross_validate_models() first.")
            return
        
        # Get predictions from all models
        predictions = {}
        probabilities = {}
        
        for model_name, results in self.cv_results.items():
            model = results['best_estimator']
            pred = model.predict(self.X_test)
            proba = model.predict_proba(self.X_test)[:, 1]
            predictions[model_name] = pred
            probabilities[model_name] = proba
        
        # Compare predictions
        model_names = list(predictions.keys())
        print("📊 Prediction Agreement Matrix:")
        print("(Values closer to 1.0 indicate more similar predictions)")
        
        agreement_matrix = np.zeros((len(model_names), len(model_names)))
        
        for i in range(len(model_names)):
            for j in range(len(model_names)):
                agreement = np.mean(predictions[model_names[i]] == predictions[model_names[j]])
                agreement_matrix[i, j] = agreement
                if i != j:
                    print(f"  {model_names[i]} <-> {model_names[j]}: {agreement:.3f}")
        
        # Check if agreement is too high
        off_diagonal = agreement_matrix[np.triu_indices_from(agreement_matrix, k=1)]
        avg_agreement = np.mean(off_diagonal)
        
        print(f"\n📈 Average inter-model agreement: {avg_agreement:.3f}")
        
        if avg_agreement > 0.95:
            print("🚨 CRITICAL: Very high agreement (>0.95) - likely data leakage or insufficient model diversity!")
        elif avg_agreement > 0.90:
            print("⚠️ WARNING: High agreement (>0.90) - investigate further")
        else:
            print("✅ Good model diversity")
        
        # Plot agreement matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(agreement_matrix, annot=True, fmt='.3f', 
                   xticklabels=model_names, yticklabels=model_names,
                   cmap='YlOrRd', vmin=0, vmax=1)
        plt.title('Model Prediction Agreement Matrix')
        plt.tight_layout()
        plt.show()
        
        return agreement_matrix, avg_agreement
    
    def analyze_misclassified_cases(self):
        """Analyze cases that all models get wrong"""
        print("\n🔍 ANALYZING MISCLASSIFIED CASES...")
        print("=" * 60)
        
        if not hasattr(self, 'cv_results') or len(self.cv_results) == 0:
            print("⚠️ No models trained yet.")
            return
        
        # Get predictions from all models
        all_predictions = {}
        all_wrong = None
        
        for model_name, results in self.cv_results.items():
            model = results['best_estimator']
            pred = model.predict(self.X_test)
            wrong = (pred != self.y_test)
            all_predictions[model_name] = pred
            
            if all_wrong is None:
                all_wrong = wrong.copy()
            else:
                all_wrong = all_wrong & wrong  # Cases ALL models get wrong
        
        # Analyze cases all models get wrong
        print(f"📊 Cases ALL models misclassify: {np.sum(all_wrong)} / {len(self.y_test)}")
        
        if np.sum(all_wrong) > 0:
            misclassified_indices = np.where(all_wrong)[0]
            misclassified_features = self.X_test.iloc[misclassified_indices]
            misclassified_targets = self.y_test.iloc[misclassified_indices]
            
            print("\n📈 Characteristics of commonly misclassified cases:")
            print(f"True labels: {misclassified_targets.value_counts().to_dict()}")
            print("\nFeature statistics:")
            print(misclassified_features.describe())
            
            # Check if they're outliers
            z_scores = np.abs(stats.zscore(misclassified_features))
            outliers_per_case = (z_scores > 3).sum(axis=1)
            extreme_outliers = outliers_per_case >= 2  # Cases with 2+ extreme features
            
            print(f"\n🎯 Cases with 2+ extreme features (Z>3): {np.sum(extreme_outliers)}")
            
            if np.sum(extreme_outliers) > 0:
                print("These might be data quality issues or edge cases")
        
        # Analyze disagreement patterns
        print("\n📊 Model Disagreement Analysis:")
        disagreement_counts = {}
        
        for i, model1 in enumerate(all_predictions.keys()):
            for j, model2 in enumerate(list(all_predictions.keys())[i+1:], i+1):
                disagreement = all_predictions[model1] != all_predictions[model2]
                disagreement_counts[f"{model1}_vs_{model2}"] = np.sum(disagreement)
        
        for pair, count in disagreement_counts.items():
            print(f"  {pair}: {count} disagreements")
        
        return all_wrong, misclassified_features if np.sum(all_wrong) > 0 else None
    
    def create_diverse_models(self):
        """Create more diverse model configurations"""
        print("\n🧠 Creating diverse model configurations...")
        
        # Original models with different philosophies
        self.diverse_models = {
            # Conservative tree model
            'LightGBM_Conservative': {
                'model': lgb.LGBMClassifier(
                    random_state=42, class_weight='balanced',
                    objective='binary', verbosity=-1,
                    learning_rate=0.01, n_estimators=500,
                    num_leaves=10, max_depth=3,
                    enable_categorical=False
                ),
                'params': {
                    'classifier__learning_rate': [0.01, 0.05],
                    'classifier__n_estimators': [200, 500],
                    'classifier__num_leaves': [5, 10, 15]
                }
            },
            
            # Aggressive tree model
            'XGBoost_Aggressive': {
                'model': xgb.XGBClassifier(
                    random_state=42, eval_metric='logloss',
                    learning_rate=0.2, max_depth=8,
                    min_child_weight=1, verbosity=0
                ),
                'params': {
                    'classifier__learning_rate': [0.1, 0.2],
                    'classifier__max_depth': [6, 8, 10],
                    'classifier__min_child_weight': [1, 3]
                }
            },
            
            # Deep random forest
            'RandomForest_Deep': {
                'model': RandomForestClassifier(
                    random_state=42, class_weight='balanced',
                    max_depth=None, min_samples_split=2,
                    min_samples_leaf=1, n_jobs=-1
                ),
                'params': {
                    'classifier__n_estimators': [100, 200, 500],
                    'classifier__max_depth': [None, 20, 30],
                    'classifier__min_samples_split': [2, 5]
                }
            },
            
            # Linear model
            'LogisticRegression': {
                'model': LogisticRegression(
                    random_state=42, class_weight='balanced',
                    max_iter=1000, solver='lbfgs'
                ),
                'params': {
                    'classifier__C': [0.1, 1.0, 10.0],
                    'classifier__penalty': ['l2']
                }
            },
            
            # Non-linear SVM
            'SVM_RBF': {
                'model': SVC(
                    random_state=42, class_weight='balanced',
                    kernel='rbf', probability=True
                ),
                'params': {
                    'classifier__C': [0.1, 1.0, 10.0],
                    'classifier__gamma': ['scale', 'auto']
                }
            },
            
            # Probabilistic model
            'NaiveBayes': {
                'model': GaussianNB(),
                'params': {
                    'classifier__var_smoothing': [1e-9, 1e-8, 1e-7]
                }
            }
        }
        
        print(f"✅ Created {len(self.diverse_models)} diverse model configurations")
        return self.diverse_models
    
    def create_diverse_pipelines(self):
        """Create pipelines with different preprocessing approaches"""
        print("\n🔧 Creating diverse preprocessing pipelines...")
        
        # Different resampling techniques
        resampling_methods = {
            'SMOTEENN': SMOTEENN(random_state=42),
            'ADASYN': ADASYN(random_state=42),
            'BorderlineSMOTE': BorderlineSMOTE(random_state=42)
        }
        
        # Different feature selection methods
        feature_selectors = {
            'statistical': SelectKBest(f_classif, k=8),
            'mutual_info': SelectKBest(mutual_info_classif, k=8),
            'no_selection': 'passthrough'
        }
        
        pipelines = {}
        
        # Create combinations
        for resample_name, resampler in resampling_methods.items():
            for fs_name, selector in feature_selectors.items():
                pipeline_name = f"{resample_name}_{fs_name}"
                
                if selector == 'passthrough':
                    pipeline = ImbPipeline([
                        ('resampler', resampler),
                        ('scaler', StandardScaler()),
                        ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
                    ])
                else:
                    pipeline = ImbPipeline([
                        ('resampler', resampler),
                        ('scaler', StandardScaler()),
                        ('feature_selection', selector),
                        ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
                    ])
                
                pipelines[pipeline_name] = pipeline
        
        print(f"✅ Created {len(pipelines)} diverse preprocessing pipelines")
        return pipelines
    
    def cross_validate_diverse_models(self, cv_folds=5):
        """Cross-validate diverse models"""
        print(f"\n🔁 Cross-validating diverse models ({cv_folds}-fold CV)...")
        
        cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        self.diverse_cv_results = {}
        
        for model_name, model_config in self.diverse_models.items():
            print(f"\n🧠 Training {model_name}...")
            
            # Create pipeline
            pipeline = ImbPipeline([
                ('smote_enn', SMOTEENN(random_state=42)),
                ('scaler', StandardScaler()),
                ('feature_selection', SelectKBest(f_classif, k=8)),
                ('classifier', model_config['model'])
            ])
            
            # Create parameter grid
            param_grid = {}
            for param, values in model_config['params'].items():
                param_grid[param] = values
            
            # Add feature selection parameters
            param_grid['feature_selection__k'] = [6, 8, 10]
            
            # Randomized search
            try:
                random_search = RandomizedSearchCV(
                    pipeline, param_grid, n_iter=15, cv=cv_strategy,
                    scoring='f1', n_jobs=-1, random_state=42, verbose=0
                )
                
                random_search.fit(self.X_train, self.y_train)
                
                self.diverse_cv_results[model_name] = {
                    'best_estimator': random_search.best_estimator_,
                    'best_params': random_search.best_params_,
                    'best_cv_score': random_search.best_score_,
                    'cv_std': random_search.cv_results_['std_test_score'][random_search.best_index_]
                }
                
                print(f"✅ {model_name} - Best CV F1: {random_search.best_score_:.4f} (±{random_search.cv_results_['std_test_score'][random_search.best_index_]:.4f})")
                
            except Exception as e:
                print(f"❌ {model_name} failed: {str(e)}")
                continue
        
        return self.diverse_cv_results
    
    def compare_all_models(self):
        """Compare original and diverse models"""
        print("\n📊 COMPREHENSIVE MODEL COMPARISON...")
        print("=" * 60)
        
        all_results = {}
        all_predictions = {}
        
        # Combine results from both original and diverse models
        combined_results = {**self.cv_results, **self.diverse_cv_results}
        
        for model_name, results in combined_results.items():
            model = results['best_estimator']
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'precision': precision_score(self.y_test, y_pred),
                'recall': recall_score(self.y_test, y_pred),
                'f1': f1_score(self.y_test, y_pred),
                'mcc': matthews_corrcoef(self.y_test, y_pred)
            }
            
            if y_proba is not None:
                metrics['roc_auc'] = roc_auc_score(self.y_test, y_proba)
                metrics['pr_auc'] = average_precision_score(self.y_test, y_proba)
            
            all_results[model_name] = metrics
            all_predictions[model_name] = {'pred': y_pred, 'proba': y_proba}
        
        # Create comparison DataFrame
        results_df = pd.DataFrame(all_results).T
        results_df = results_df.sort_values('f1', ascending=False)
        
        print("🏆 COMPLETE MODEL RANKING:")
        print("-" * 40)
        for i, (model, row) in enumerate(results_df.iterrows(), 1):
            print(f"{i:2d}. {model:20s} | F1: {row['f1']:.4f} | ROC-AUC: {row.get('roc_auc', 'N/A')}")
        
        return results_df, all_predictions
    
    def plot_comprehensive_comparison(self, results_df, all_predictions):
        """Plot comprehensive model comparison"""
        print("\n📊 Generating comprehensive comparison plots...")
        
        # 1. Performance metrics comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # F1 Score comparison
        results_df['f1'].plot(kind='barh', ax=axes[0,0], color='skyblue')
        axes[0,0].set_title('F1 Score Comparison')
        axes[0,0].set_xlabel('F1 Score')
        
        # ROC-AUC comparison
        if 'roc_auc' in results_df.columns:
            results_df['roc_auc'].plot(kind='barh', ax=axes[0,1], color='lightgreen')
            axes[0,1].set_title('ROC-AUC Comparison')
            axes[0,1].set_xlabel('ROC-AUC')
        
        # Precision vs Recall scatter
        axes[1,0].scatter(results_df['recall'], results_df['precision'], 
                         s=100, alpha=0.7, c=results_df['f1'], cmap='viridis')
        axes[1,0].set_xlabel('Recall')
        axes[1,0].set_ylabel('Precision')
        axes[1,0].set_title('Precision vs Recall (colored by F1)')
        
        # MCC comparison
        results_df['mcc'].plot(kind='barh', ax=axes[1,1], color='coral')
        axes[1,1].set_title('Matthews Correlation Coefficient')
        axes[1,1].set_xlabel('MCC')
        
        plt.tight_layout()
        plt.show()
        
        # 2. Confusion matrices for top 3 models
        top_3_models = results_df.head(3).index.tolist()
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        for idx, model_name in enumerate(top_3_models):
            cm = confusion_matrix(self.y_test, all_predictions[model_name]['pred'])
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['No Disease', 'Disease'],
                       yticklabels=['No Disease', 'Disease'],
                       ax=axes[idx])
            axes[idx].set_title(f'{model_name}\nF1: {results_df.loc[model_name, "f1"]:.3f}')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.show()
    
    def run_comprehensive_investigation(self):
        """Run the complete investigation pipeline"""
        print("🚀 STARTING COMPREHENSIVE INVESTIGATION...")
        print("=" * 60)
        
        # 1. Load and explore data
        self.load_and_explore_data()
        
        # 2. Preprocess data
        self.preprocess_data()
        
        # 3. Split data
        self.split_data()
        
        # 4. Investigate data leakage
        high_corr, suspicious_features = self.investigate_data_leakage()
        
        # 5. Train original models (you should run your original pipeline first)
        print("\n⚠️ Please run your original cross_validate_models() first, then call this method")
        
        # 6. Create and train diverse models
        self.create_diverse_models()
        self.cross_validate_diverse_models()
        
        # 7. Analyze prediction agreement
        if hasattr(self, 'cv_results') and len(self.cv_results) > 0:
            agreement_matrix, avg_agreement = self.analyze_prediction_agreement()
        
        # 8. Analyze misclassified cases
        all_wrong, misclassified = self.analyze_misclassified_cases()
        
        # 9. Compare all models
        results_df, all_predictions = self.compare_all_models()
        
        # 10. Plot comprehensive comparison
        self.plot_comprehensive_comparison(results_df, all_predictions)
        
        # 11. Final recommendations
        self.generate_recommendations(avg_agreement if 'avg_agreement' in locals() else None, 
                                    high_corr, suspicious_features)
        
        return {
            'results_df': results_df,
            'all_predictions': all_predictions,
            'agreement_matrix': agreement_matrix if 'agreement_matrix' in locals() else None,
            'misclassified_cases': misclassified,
            'investigation_summary': {
                'high_correlations': high_corr,
                'suspicious_features': suspicious_features,
                'avg_agreement': avg_agreement if 'avg_agreement' in locals() else None
            }
        }
    
    def generate_recommendations(self, avg_agreement, high_corr, suspicious_features):
        """Generate actionable recommendations based on investigation"""
        print("\n🎯 RECOMMENDATIONS BASED ON INVESTIGATION:")
        print("=" * 60)
        
        # Check agreement level
        if avg_agreement is not None:
            if avg_agreement > 0.95:
                print("🚨 CRITICAL ISSUE: Very high model agreement (>95%)")
                print("   → Likely data leakage or insufficient model diversity")
                print("   → Actions: Review feature engineering, check temporal leakage")
                
            elif avg_agreement > 0.90:
                print("⚠️ HIGH AGREEMENT: Models are too similar (>90%)")
                print("   → Consider more diverse algorithms or preprocessing")
                
            else:
                print("✅ GOOD DIVERSITY: Healthy model disagreement")
        
        # Check correlations
        if len(high_corr) > 0:
            print(f"\n📊 HIGH FEATURE CORRELATIONS: {len(high_corr)} pairs found")
            print("   → Consider feature selection or dimensionality reduction")
            
        # Check suspicious features
        if len(suspicious_features) > 0:
            print(f"\n⚠️ SUSPICIOUS FEATURES: {len(suspicious_features)} with high target correlation")
            print("   → Investigate these features for potential leakage")
            for feat, corr in suspicious_features.items():
                print(f"     - {feat}: {corr:.3f}")
        
        # General recommendations
        print("\n💡 GENERAL RECOMMENDATIONS:")
        print("   1. Use ensemble methods to combine diverse models")
        print("   2. Focus on recall optimization for medical diagnosis")
        print("   3. Implement proper temporal validation if time-series")
        print("   4. Consider cost-sensitive learning for class imbalance")
        print("   5. Validate on external dataset before deployment")


# Usage example and integration with your existing code
def main():
    """Main function demonstrating the investigation pipeline"""
    
    # Initialize the enhanced predictor
    predictor = EnhancedHeartDiseasePredictor('dataset/heart.csv')
    
    # First, run your original pipeline to get baseline results
    print("📋 Step 1: Running original pipeline...")
    # You would run your existing HeartDiseasePredictor here first
    # Then copy the cv_results to the enhanced predictor
    
    # For demonstration, let's run the investigation
    print("\n📋 Step 2: Running comprehensive investigation...")
    
    # Load and preprocess data
    predictor.load_and_explore_data()
    predictor.preprocess_data()
    predictor.split_data()
    
    # Run investigations
    high_corr, suspicious_features = predictor.investigate_data_leakage()
    
    # Create and test diverse models
    predictor.create_diverse_models()
    predictor.cross_validate_diverse_models()
    
    # If you have original results, you can analyze them
    # predictor.cv_results = your_original_cv_results  # Copy from original pipeline
    # agreement_matrix, avg_agreement = predictor.analyze_prediction_agreement()
    
    # Compare all models
    results_df, all_predictions = predictor.compare_all_models()
    
    print("\n🎉 Investigation complete!")
    return predictor, results_df


if __name__ == "__main__":
    predictor, results = main()
