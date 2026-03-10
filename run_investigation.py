# run_investigation.py
from investigate_models import EnhancedHeartDiseasePredictor
from main import HeartDiseasePredictor  # Import your original class

def run_complete_investigation():
    """Step-by-step investigation process"""
    
    print("🚀 STARTING COMPLETE INVESTIGATION")
    print("=" * 60)
    
    # STEP 1: Run original pipeline
    print("\n📋 STEP 1: Running original pipeline...")
    original_predictor = HeartDiseasePredictor('dataset/heart.csv')
    original_results = original_predictor.run_complete_pipeline()
    
    # STEP 2: Initialize enhanced predictor
    print("\n📋 STEP 2: Setting up investigation...")
    enhanced_predictor = EnhancedHeartDiseasePredictor('dataset/heart.csv')
    enhanced_predictor.load_and_explore_data()
    enhanced_predictor.preprocess_data()
    enhanced_predictor.split_data()
    
    # STEP 3: Copy original results for comparison
    print("\n📋 STEP 3: Copying original results...")
    enhanced_predictor.cv_results = original_predictor.cv_results
    enhanced_predictor.X_train = original_predictor.X_train
    enhanced_predictor.X_test = original_predictor.X_test
    enhanced_predictor.y_train = original_predictor.y_train
    enhanced_predictor.y_test = original_predictor.y_test
    
    # STEP 4: Investigate data leakage
    print("\n📋 STEP 4: Investigating data leakage...")
    high_corr, suspicious_features = enhanced_predictor.investigate_data_leakage()
    
    # STEP 5: Analyze model agreement
    print("\n📋 STEP 5: Analyzing model similarity...")
    agreement_matrix, avg_agreement = enhanced_predictor.analyze_prediction_agreement()
    
    # STEP 6: Analyze misclassified cases
    print("\n📋 STEP 6: Analyzing commonly missed cases...")
    all_wrong, misclassified = enhanced_predictor.analyze_misclassified_cases()
    
    # STEP 7: Create diverse models
    print("\n📋 STEP 7: Creating diverse models...")
    enhanced_predictor.create_diverse_models()
    enhanced_predictor.cross_validate_diverse_models()
    
    # STEP 8: Compare everything
    print("\n📋 STEP 8: Comprehensive comparison...")
    results_df, all_predictions = enhanced_predictor.compare_all_models()
    enhanced_predictor.plot_comprehensive_comparison(results_df, all_predictions)
    
    # STEP 9: Generate recommendations
    print("\n📋 STEP 9: Generating recommendations...")
    enhanced_predictor.generate_recommendations(avg_agreement, high_corr, suspicious_features)
    
    return enhanced_predictor, results_df, {
        'agreement_score': avg_agreement,
        'high_correlations': high_corr,
        'suspicious_features': suspicious_features
    }

if __name__ == "__main__":
    predictor, results, investigation = run_complete_investigation()
