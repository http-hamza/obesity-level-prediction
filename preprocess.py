import pandas as pd
import numpy as np
import joblib

class Preprocessor:
    def __init__(self):
        self.models_dir = "models/"
        
    def preprocess_obesity(self, input_data):
        """
        Prepares input for the Obesity VotingClassifier.
        """
        try:
            # Load artifacts
            columns = joblib.load(f"{self.models_dir}obesity_columns.pkl")
            encoders = joblib.load(f"{self.models_dir}obesity_label_encoders_clean.pkl")
            scaler = joblib.load(f"{self.models_dir}obesity_scaler.pkl")
        except FileNotFoundError:
            return None, "Model files not found. Did you run the training notebook?"

        # Create DataFrame from input
        df = pd.DataFrame([input_data])
        
        # Ensure column order matches training
        # If columns are missing, this will fail safely or we can fill 0
        try:
            df = df[columns]
        except KeyError as e:
            return None, f"Missing input fields: {e}"
        
        # Apply Label Encoding to categorical columns
        for col, encoder in encoders.items():
            if col in df.columns:
                try:
                    # Convert string input to integer class
                    # Handle unknown categories by assigning a default (e.g., 0)
                    val = df.iloc[0][col]
                    if val in encoder.classes_:
                        df[col] = encoder.transform([val])
                    else:
                        df[col] = 0 # Fallback
                except Exception:
                    df[col] = 0
        
        # Scale features using the now correctly trained scaler
        try:
            X_scaled = scaler.transform(df)
        except ValueError as e:
            return None, f"Scaling Error: {str(e)}. (Ensure you re-trained the model with the fix provided!)"
            
        return X_scaled, None

    def preprocess_weight_change(self, input_data):
        """
        Prepares input for the Weight Change Linear Regression.
        """
        try:
            model_columns = joblib.load(f"{self.models_dir}weight_columns.pkl")
            scaler = joblib.load(f"{self.models_dir}weight_scaler.pkl")
        except FileNotFoundError:
            return None, "Weight model artifacts not found."

        # Manual One-Hot Encoding Construction
        df_processed = pd.DataFrame(0, index=[0], columns=model_columns)
        
        # 1. Fill Numerical Data
        numeric_map = {
            'Age': 'Age', 
            'Current Weight (lbs)': 'Current Weight (lbs)', 
            'BMR (Calories)': 'BMR (Calories)',
            'Daily Calories Consumed': 'Daily Calories Consumed',
            'Daily Caloric Surplus/Deficit': 'Daily Caloric Surplus/Deficit',
            'Duration (weeks)': 'Duration (weeks)', 
            'Stress Level': 'Stress Level', 
            'Final Weight (lbs)': 'Final Weight (lbs)'
        }
        for model_col, input_key in numeric_map.items():
            if model_col in df_processed.columns:
                df_processed[model_col] = input_data.get(input_key, 0)

        # 2. Fill Categorical Data (One-Hot)
        # Gender
        if input_data['Gender'] == 'M':
            df_processed['Gender_M'] = 1
            
        # Physical Activity
        activity_col = f"Physical Activity Level_{input_data['Physical Activity Level']}"
        if activity_col in df_processed.columns:
            df_processed[activity_col] = 1
            
        # Sleep Quality
        sleep_col = f"Sleep Quality_{input_data['Sleep Quality']}"
        if sleep_col in df_processed.columns:
            df_processed[sleep_col] = 1

        # Scale
        X_scaled = scaler.transform(df_processed)
        return X_scaled, None

    def preprocess_bodyfat(self, input_data):
        """
        Prepares input for Body Fat Regression.
        """
        try:
            columns = joblib.load(f"{self.models_dir}bodyfat_columns.pkl")
        except FileNotFoundError:
            return None, "Bodyfat model artifacts not found."

        df = pd.DataFrame([input_data])
        
        # Ensure correct order
        df = df[columns]
        
        return df, None