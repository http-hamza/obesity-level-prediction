import joblib
import numpy as np

class Predictor:
    def __init__(self):
        self.models_dir = "models/"
        self.obesity_model = None
        self.weight_model = None
        self.bodyfat_model = None
        
        # Labels from your dataset
        self.obesity_labels = [
            'Insufficient_Weight', 'Normal_Weight', 'Obesity_Type_I',
            'Obesity_Type_II', 'Obesity_Type_III', 'Overweight_Level_I',
            'Overweight_Level_II'
        ]

    def _load(self, model_type):
        if model_type == 'obesity' and self.obesity_model is None:
            self.obesity_model = joblib.load(f"{self.models_dir}obesity_model.pkl")
        elif model_type == 'weight' and self.weight_model is None:
            self.weight_model = joblib.load(f"{self.models_dir}weight_model.pkl")
        elif model_type == 'bodyfat' and self.bodyfat_model is None:
            self.bodyfat_model = joblib.load(f"{self.models_dir}bodyfat_model.pkl")

    def predict_obesity(self, X):
        try:
            self._load('obesity')
            pred = self.obesity_model.predict(X)[0]
            
            # If the model returns an integer (encoded), map it. 
            # If it returns a string, return it directly.
            try:
                idx = int(pred)
                return self.obesity_labels[idx], None
            except ValueError:
                return pred, None
                
        except Exception as e:
            return None, str(e)

    def predict_weight_change(self, X):
        try:
            self._load('weight')
            pred = self.weight_model.predict(X)[0]
            return round(pred, 2), None
        except Exception as e:
            return None, str(e)

    def predict_bodyfat(self, X):
        try:
            self._load('bodyfat')
            pred = self.bodyfat_model.predict(X)[0]
            return round(pred, 2), None
        except Exception as e:
            return None, str(e)