# Gradio UI, 사용자 입력 -> Top 3 진료과 추천
import pickle
import numpy as np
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


def predict_top3(symptom_vector):
    probs = model.predict_proba([symptom_vector])
    top3_idx = np.argsort(probs, axis=1)[:, -3:][:, ::-1]
    top3_classes = le.inverse_transform(top3_idx[0])
    top3_probs = probs[0][top3_idx[0]]
    return {cls: float(prob) for cls, prob in zip(top3_classes, top3_probs)}

iface = gr.Interface(fn=predict_top3, inputs="text", outputs="label")
iface.launch()
