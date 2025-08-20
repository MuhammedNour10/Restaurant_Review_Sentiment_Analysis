import streamlit as st
import joblib

# تحميل النموذج والـ TF-IDF
model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

st.title("🍔 Restaurant Review Sentiment Analysis")

# إدخال المستخدم
review = st.text_area("اكتب تقييمك عن المطعم:")

if st.button("تحليل التقييم"):
    if review.strip():
        # تحويل النص لتمثيل عددي
        X = tfidf.transform([review])
        prediction = model.predict(X)[0]
        
        if prediction == "positive":
            st.success("🎉 التقييم إيجابي (Positive)")
        else:
            st.error("😞 التقييم سلبي (Negative)")
    else:
        st.warning("رجاءً أدخل نص قبل التحليل.")
