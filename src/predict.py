# Gradio UI, 사용자 입력 -> Top 3 진료과 추천
import pickle
import numpy as np
import pandas as pd
import gradio as gr

with open("../models/rf_model.pkl", "rb") as f:
    model = pickle.load(f)

# LabelEncoder도 불러오기 (필요 시)
import pickle
with open("../models/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# 증상 컬럼 가져오기
train_df = pd.read_csv("data/Training.csv").drop(columns=["Unnamed: 133"], errors='ignore')
symptom_columns = [col for col in train_df.columns if col != "prognosis"]

# 증상 벡터화
def symptom_to_vector(user_input):
    vector = np.zeros(len(symptom_columns)) # 벡터 초기화
    input_symptoms = [s.strip() for s in user_input.split(",")] # 사용자 입력 처리
    # 벡터화
    for i, symptom in enumerate(symptom_columns):
        if symptom in input_symptoms:
            vector[i] = 1
    return vector

# 진료 과 추천 함수
def predict_top3(user_input):
    vector = symptom_to_vector(user_input)
    probs = model.predict_proba([vector])[0]
    top3_idx = np.argsort(probs)[-3:][::-1]
    top3_classes = le.inverse_transform(top3_idx)
    top3_probs = probs[top3_idx]
    
    return {cls: round(float(prob)*100, 2) for cls, prob in zip(top3_classes, top3_probs)}

iface = gr.Interface(fn=predict_top3, inputs="text", outputs="label")
iface.launch()
