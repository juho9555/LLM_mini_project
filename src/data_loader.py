# CSV 불러오기, 전처리, X/Y 분리
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

def load_data(train_path="data/Training.csv", test_path="data/Testing.csv"):
    # CSV 불러오기
    train = pd.read_csv(train_path).drop(columns=["Unnamed: 133"], errors='ignore')
    test = pd.read_csv(test_path).drop(columns=["Unnamed: 133"], errors='ignore')
    
    # X / y 분리
    X_train = train.drop(columns=["prognosis"])
    y_train = train["prognosis"]
    
    X_test = test.drop(columns=["prognosis"])
    y_test = test["prognosis"]
    
    # 라벨 인코딩
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_test_encoded = le.transform(y_test)
    
    # LabelEncoder 저장 (predict.py에서 사용)
    with open("../models/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    
    return X_train, X_test, y_train_encoded, y_test_encoded, le