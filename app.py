import streamlit as st
import fitz
from transformers import BertTokenizer, BertModel
import torch
import numpy as np
import joblib

st.title("💼 AI Resume Quality Analyzer")
st.write("Upload your resume (PDF) to check your job-fit score.")

model = joblib.load("resume_model.pkl")
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
bert = BertModel.from_pretrained("bert-base-uncased")

def extract_text_from_pdf(uploaded_file):
    text = ""
    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text()
    return text

def get_embedding(text):
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=100)
    with torch.no_grad():
        outputs = bert(**inputs)
    return outputs.last_hidden_state.mean(dim=1).numpy()

uploaded = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

if uploaded:
    text = extract_text_from_pdf(uploaded)
    st.text_area("Extracted Resume Text:", text[:1000])
    
    emb = get_embedding(text)
    score = model.predict_proba(emb)[0][1] * 100
    
    st.success(f"⭐ Resume Quality Score: {score:.2f}%")
    if score > 70:
        st.write("✅ Great Resume! You’re job-ready.")
    else:
        st.write("⚙️ Improve your resume by adding technical skills or project experience.")
