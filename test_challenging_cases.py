"""
Challenging Heart Disease Test Cases
Advanced testing script for edge cases and complex patient scenarios
"""

import pandas as pd
import joblib
import numpy as np
import os
import sys

# Required columns in exact order
REQUIRED_COLUMNS = [
    'age', 'anaemia', 'creatinine_phosphokinase', 'diabetes', 'ejection_fraction',
    'high_blood_pressure', 'platelets', 'serum_creatinine', 'serum_sodium', 
    'sex', 'smoking', 'time'
]

MODEL_FILE = 'best_heart_disease_model_inference.pkl'

def load_model():
    """Load the trained heart disease prediction model"""
    try:
        print("🔍 Loading trained model...")
        model = joblib.load(MODEL_FILE)
        print(f"✅ Model loaded successfully from {MODEL_FILE}")
        return model
    except FileNotFoundError:
        print(f"❌ Error: Model file '{MODEL_FILE}' not found!")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        sys.exit(1)

def analyze_challenging_cases(model):
    """Analyze the challenging test cases"""
    print("\n" + "="*80)
    print("🎯 CHALLENGING HEART DISEASE TEST CASES ANALYSIS")
    print("="*80)
    
    # Load challenging cases
    try:
        df = pd.read_csv('challenging_patients.csv')
        print(f"📂 Loaded {len(df)} challenging test cases")
    except FileNotFoundError:
        print("❌ Error: 'challenging_patients.csv' not found!")
        print("   Please create the file with the challenging test data first.")
        return
    
    # Validate columns
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        print(f"❌ Missing columns: {missing_cols}")
        return
    
    # Reorder columns
    df = df[REQUIRED_COLUMNS]
    
    # Make predictions
    predictions = model.predict(df)
    probabilities = model.predict_proba(df)[:, 1]
    
    # Case descriptions for interpretation
    case_descriptions = [
        "95yo Female - Extreme age, multiple severe factors",
        "42yo Male - Young but very high CPK + smoker", 
        "78yo Male - Elderly, severe heart failure",
        "35yo Female - Very young, excellent heart function",
        "88yo Male - Very elderly, extreme CPK elevation",
        "45yo Female - Middle-aged, mixed risk factors",
        "82yo Male - Elderly, severe heart dysfunction", 
        "29yo Female - Very young, minimal risk factors",
        "75yo Male - Elderly, moderate-severe dysfunction",
        "52yo Male - Middle-aged, mixed moderate risks"
    ]
    
    # Expected risk categories
    expected_risks = [
        "EXTREME", "MODERATE", "EXTREME", "LOW", "EXTREME", 
        "HIGH", "EXTREME", "LOW", "HIGH", "MODERATE"
    ]
    
    print("\n📊 DETAILED CASE-BY-CASE ANALYSIS:")
    print("-" * 80)
    
    for i, (idx, row) in enumerate(df.iterrows()):
        pred = predictions[i]
        prob = probabilities[i]
        
        # Risk categorization
        if prob >= 0.85:
            risk_level = "EXTREME RISK 🚨"
            risk_color = "🚨"
        elif prob >= 0.70:
            risk_level = "HIGH RISK ⚠️"
            risk_color = "⚠️"
        elif prob >= 0.40:
            risk_level = "MODERATE RISK ⚡"
            risk_color = "⚡"
        else:
            risk_level = "LOW RISK ✅"
            risk_color = "✅"
        
        print(f"\n🏥 CASE {i+1}: {case_descriptions[i]}")
        print(f"   Key Features: Age={row['age']}, EF={row['ejection_fraction']}%, CPK={row['creatinine_phosphokinase']}")
        print(f"   Prediction: {int(pred)} ({'Disease' if pred == 1 else 'No Disease'})")
        print(f"   Probability: {prob:.3f} ({prob*100:.1f}%)")
        print(f"   Risk Level: {risk_level}")
        print(f"   Expected: {expected_risks[i]} | Model Says: {risk_level.split()[0]}")
        
        # Flag unexpected results
        if expected_risks[i] == "EXTREME" and prob < 0.70:
            print("   ⚠️  POTENTIAL ISSUE: Expected extreme risk but got lower prediction")
        elif expected_risks[i] == "LOW" and prob > 0.40:
            print("   ⚠️  POTENTIAL ISSUE: Expected low risk but got higher prediction")
    
    # Summary statistics
    print("\n" + "="*80)
    print("📈 CHALLENGING CASES SUMMARY")
    print("="*80)
    
    extreme_cases = sum(probabilities >= 0.85)
    high_cases = sum((probabilities >= 0.70) & (probabilities < 0.85))
    moderate_cases = sum((probabilities >= 0.40) & (probabilities < 0.70))
    low_cases = sum(probabilities < 0.40)
    
    print(f"📊 Risk Distribution:")
    print(f"   🚨 Extreme Risk (≥85%): {extreme_cases} cases ({extreme_cases/len(df)*100:.1f}%)")
    print(f"   ⚠️  High Risk (70-84%): {high_cases} cases ({high_cases/len(df)*100:.1f}%)")
    print(f"   ⚡ Moderate Risk (40-69%): {moderate_cases} cases ({moderate_cases/len(df)*100:.1f}%)")
    print(f"   ✅ Low Risk (<40%): {low_cases} cases ({low_cases/len(df)*100:.1f}%)")
    
    print(f"\n📈 Statistical Summary:")
    print(f"   Average Probability: {probabilities.mean():.3f}")
    print(f"   Highest Probability: {probabilities.max():.3f}")
    print(f"   Lowest Probability: {probabilities.min():.3f}")
    print(f"   Standard Deviation: {probabilities.std():.3f}")
    
    print(f"\n🎯 Predicted Outcomes:")
    disease_cases = sum(predictions)
    print(f"   Disease Predicted: {disease_cases} cases ({disease_cases/len(df)*100:.1f}%)")
    print(f"   No Disease Predicted: {len(df)-disease_cases} cases ({(len(df)-disease_cases)/len(df)*100:.1f}%)")
    
    # Model performance assessment
    print("\n" + "="*80)
    print("🔍 MODEL PERFORMANCE ASSESSMENT")
    print("="*80)
    
    # Check for concerning patterns
    concerns = []
    
    if probabilities.std() < 0.1:
        concerns.append("⚠️ Low probability variance - model might lack confidence")
    
    if sum(probabilities > 0.95) > len(df) * 0.3:
        concerns.append("⚠️ Too many extreme high probabilities - possible overconfidence")
    
    if sum(probabilities < 0.05) > len(df) * 0.3:
        concerns.append("⚠️ Too many extreme low probabilities - possible overconfidence")
    
    # Check young patient handling
    young_patients = df[df['age'] < 40]
    if len(young_patients) > 0:
        young_probs = probabilities[df['age'] < 40]
        if young_probs.mean() > 0.6:
            concerns.append("⚠️ Young patients getting high risk - check age bias")
    
    # Check elderly patient handling  
    elderly_patients = df[df['age'] > 80]
    if len(elderly_patients) > 0:
        elderly_probs = probabilities[df['age'] > 80]
        if elderly_probs.mean() < 0.7:
            concerns.append("⚠️ Very elderly patients getting low risk - unusual")
    
    if concerns:
        print("🚨 POTENTIAL CONCERNS IDENTIFIED:")
        for concern in concerns:
            print(f"   {concern}")
    else:
        print("✅ NO MAJOR CONCERNS - Model behavior appears reasonable")
    
    print("\n💡 RECOMMENDATIONS:")
    print("   1. Review cases where model disagrees with clinical expectation")
    print("   2. Consider ensemble voting for borderline cases (40-70%)")
    print("   3. Set decision thresholds based on clinical risk tolerance")
    print("   4. Validate extreme predictions with domain experts")
    
    # Save detailed results
    results_df = df.copy()
    results_df['Predicted_Label'] = predictions.astype(int)
    results_df['Predicted_Probability'] = probabilities.round(3)
    results_df['Risk_Category'] = pd.cut(probabilities, 
                                        bins=[0, 0.4, 0.7, 0.85, 1.0], 
                                        labels=['Low', 'Moderate', 'High', 'Extreme'])
    results_df['Case_Description'] = case_descriptions
    results_df['Expected_Risk'] = expected_risks
    
    results_df.to_csv('challenging_cases_results.csv', index=False)
    print(f"\n💾 Detailed results saved to 'challenging_cases_results.csv'")

def test_extreme_individual_cases(model):
    """Test specific extreme cases individually"""
    print("\n" + "="*80)
    print("🧪 EXTREME INDIVIDUAL CASE TESTING")
    print("="*80)
    
    extreme_cases = {
        "Ultra High Risk - 95yo with heart failure": {
            'age': 95, 'anaemia': 1, 'creatinine_phosphokinase': 45, 'diabetes': 1, 
            'ejection_fraction': 15, 'high_blood_pressure': 1, 'platelets': 89000, 
            'serum_creatinine': 3.8, 'serum_sodium': 125, 'sex': 0, 'smoking': 0, 'time': 8
        },
        "Healthy Young Adult": {
            'age': 29, 'anaemia': 0, 'creatinine_phosphokinase': 150, 'diabetes': 0, 
            'ejection_fraction': 58, 'high_blood_pressure': 0, 'platelets': 320000, 
            'serum_creatinine': 1.0, 'serum_sodium': 139, 'sex': 0, 'smoking': 0, 'time': 200
        },
        "Extreme CPK Elevation": {
            'age': 88, 'anaemia': 0, 'creatinine_phosphokinase': 8000, 'diabetes': 1, 
            'ejection_fraction': 18, 'high_blood_pressure': 1, 'platelets': 105000, 
            'serum_creatinine': 3.5, 'serum_sodium': 127, 'sex': 1, 'smoking': 0, 'time': 6
        }
    }
    
    for case_name, patient_data in extreme_cases.items():
        df = pd.DataFrame([patient_data])
        prediction = model.predict(df)[0]
        probability = model.predict_proba(df)[0][1]
        
        print(f"\n🏥 {case_name}:")
        print(f"   Prediction: {int(prediction)} ({'Disease' if prediction == 1 else 'No Disease'})")
        print(f"   Probability: {probability:.3f} ({probability*100:.1f}%)")
        
        if probability >= 0.85:
            print("   Assessment: ✅ Appropriately HIGH risk")
        elif probability <= 0.15:
            print("   Assessment: ✅ Appropriately LOW risk")
        else:
            print("   Assessment: ⚠️ Moderate risk - review case")

def main():
    """Main function to run challenging case testing"""
    print("🚀 ADVANCED HEART DISEASE MODEL TESTING")
    print("Testing model performance on challenging and edge cases")
    print("="*80)
    
    # Load model
    model = load_model()
    
    # Run challenging cases analysis
    analyze_challenging_cases(model)
    
    # Test extreme individual cases
    test_extreme_individual_cases(model)
    
    print("\n" + "="*80)
    print("🎉 CHALLENGING CASE TESTING COMPLETE!")
    print("="*80)
    print("📋 Files created:")
    print("   - challenging_cases_results.csv (detailed results)")
    print("💡 Review the results to assess model robustness and reliability")

if __name__ == "__main__":
    main()
