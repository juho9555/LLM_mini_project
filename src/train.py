# 모델 학습, Top-K 추천 준비, 학습 모델 저장
import pickle
from sklearn.ensemble import RandomForestClassifier
from data_loader import load_data

X_train, X_test, y_train, y_test, le = load_data("../data/Training.csv", "../data/Testing.csv")

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 모델 저장
with open("../models/rf_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("모델 학습 완료 및 저장됨")
