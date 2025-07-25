import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1_score': f1_score(y_test, y_pred, average='weighted')
    }
    
    return metrics, y_pred

def print_metrics(metrics):

    print("نتائج تقييم النموذج:")
    print(f"الدقة (Accuracy): {metrics['accuracy']:.4f}")
    print(f"الدقة (Precision): {metrics['precision']:.4f}")
    print(f"الاستدعاء (Recall): {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")

def predict_new_sample(model, scaler, feature_names, **kwargs):

    features = []
    for feature in feature_names:
        if feature in kwargs:
            features.append(kwargs[feature])
        else:
            raise ValueError(f"Missing value for feature: {feature}")
    
    features_scaled = scaler.transform([features])
    
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0] if hasattr(model, 'predict_proba') else None
    
    return prediction, probability

