
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pickle  
import os

def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)

    df.dropna(inplace=True)

    X = df.drop('target', axis=1)
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns

if __name__ == "__main__":
    base_path = 'd:/Programming/python/The_Machine_Learning/ml_heart_disease_project'
    path_data = os.path.join(base_path,'data/raw/hart_diseasis.csv')
    path_save = os.path.join(base_path,'data/processed/')
    X_train, X_test, y_train, y_test,scaler,feat_name = load_and_preprocess_data(path_data)
    np.save(os.path.join(path_save,'X_train.npy'),X_train)
    np.save(os.path.join(path_save,'X_test.npy'),X_test)
    np.save(os.path.join(path_save,'y_train.npy'),y_train)
    np.save(os.path.join(path_save,'y_test.npy'),y_test)
    
    with open(os.path.join(path_save,'scaler.pkl'),"wb") as f:
        pickle.dump(scaler,f)
    f.close()
    
    with open(os.path.join(path_save,'feature_names.pkl'),"wb") as f:
        pickle.dump(feat_name,f)
    f.close()
    
