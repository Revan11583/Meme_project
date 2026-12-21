import cv2
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import random
import os

st.set_page_config(page_title="AI Emotion Meme Matcher 🎭", layout="wide")

st.markdown("<h1 style='text-align: center;'>🎭 AI Emotion Meme Matcher</h1>", unsafe_allow_html=True)
st.divider()

MODEL_PATH = "my_custom_emotion_model.h5"
CASCADE_PATH = "haarcascade_frontalface_default.xml"

@st.cache_resource
def load_resources():
    model = load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if not os.path.exists(CASCADE_PATH) and face_cascade.empty():
        face_cascade = None
    elif os.path.exists(CASCADE_PATH):
        face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    return model, face_cascade

my_model, face_cascade = load_resources()


CLASS_LABELS = sorted(['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'])

POPULAR_MEMES = {
    "happy": [
        "https://media.tenor.com/YYbqPqvXHn8AAAAe/funny-dogs-me-so-happy.png",
        "https://content.imageresizer.com/images/memes/Mr-Bean-Happy-face-meme-6.jpg",
        "https://pbs.twimg.com/media/GQj4z_6akAEeWbt.jpg"
    ],
    "angry": [
        "https://media.tenor.com/7XkuPqVP5qUAAAAe/sinirli-sigma.png",
        "https://i.redd.it/gyyxzm140hy51.png",
        "https://makeameme.org/media/templates/angry.jpg"
    ],
    "sad": [
        "https://cdn-useast1.kapwing.com/static/templates/sad-kermit-meme-maker-full-8ad91b08.webp",
        "https://i.redd.it/15hx93fujui61.jpg",
        "https://pbs.twimg.com/media/D7PA3jSUIAA9DFF.jpg"
    ],
    "surprise": [
        "https://media.tenor.com/_zWYqfZdneIAAAAe/shocked-face-shocked-meme.png",
        "https://cdn-useast1.kapwing.com/static/templates/surprised-koala-meme-template-full-e084d34f.webp",
        "https://i.pinimg.com/736x/d9/31/8e/d9318e71e3c681ad78ecd19e10f43907.jpg"
    ],
    "neutral": [
        "https://media.tenor.com/xfUSQ2ZQ2I0AAAAe/%D0%BC%D0%B5%D0%BC.png",
        "https://i.pinimg.com/736x/70/d2/c3/70d2c312b6690e840a14e278525790b0.jpg",
        "https://pbs.twimg.com/media/FX12Fk5UUAIn5Oo.jpg"
    ],
    "fear": [
        "https://media.tenor.com/ce1bT7v09f4AAAAe/white-dog-shaking.png",
        "https://media.tenor.com/xjDrj1dM3m8AAAAe/scary-cat.png"
    ],
    "disgust": [
        "https://i.pinimg.com/474x/26/db/61/26db61bfe1729be8498db2d599936bd2.jpg",
        "https://static0.srcdn.com/wordpress/wp-content/uploads/2026/03/homelander-looking-disgusted-in-the-boys-season-5-trailer.jpg"
    ]
}

if my_model is None:
    st.error(f"❌ '{MODEL_PATH}' faylı tapılmadı! Öncə `python train_model.py` işlədib modeli öyrədin.")
else:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("📸 Şəkil Çək")
        img_buffer = st.camera_input("Kameraya Baxın")

    if img_buffer is not None:
        bytes_data = img_buffer.getvalue()
        cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4)

        if len(faces) > 0:
            (x, y, w, h) = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
            roi_gray = gray[y:y+h, x:x+w]
        else:
            roi_gray = gray

        resized = cv2.resize(roi_gray, (48, 48))
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, 48, 48, 1))

        predictions = my_model.predict(reshaped)[0]
        class_idx = np.argmax(predictions)
        detected_emotion = CLASS_LABELS[class_idx]

        az_emotions = {
            "angry": "Əsəbi 😡",
            "disgust": "İyrənmiş 🤢",
            "fear": "Qorxmuş 😨",
            "happy": "Xoşbəxt 😄",
            "neutral": "Sakit / Normal 😐",
            "sad": "Kədərli 🥺",
            "surprise": "Təəccüblü 😲"
        }

        with col_right:
            st.subheader("🎯 Nəticə")
            st.success(f"Emosiya: **{az_emotions.get(detected_emotion, detected_emotion)}**")

            meme_url = random.choice(POPULAR_MEMES.get(detected_emotion, POPULAR_MEMES["neutral"]))
            st.image(meme_url, width=420)