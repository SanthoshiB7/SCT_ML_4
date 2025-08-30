import streamlit as st
import numpy as np
import cv2
import joblib

@st.cache_resource
def load_model():
    return joblib.load("svm_sign_mnist.pkl")

model = load_model()

label_map = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E",
    5: "F", 6: "G", 7: "H", 8: "I", 9: "K",
    10: "L", 11: "M", 12: "N", 13: "O", 14: "P",
    15: "Q", 16: "R", 17: "S", 18: "T", 19: "U",
    20: "V", 21: "W", 22: "X", 23: "Y"
}

st.title("🤚 Hand Gesture Recognition Web App")
st.write("Upload a hand gesture image (28x28 grayscale). The app will predict the ASL letter (A–Y, excluding J & Z).")

uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    img_resized = cv2.resize(img, (28, 28))
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    st.image(img_gray, caption="Preprocessed Image (28×28 Grayscale)", width=150, channels="GRAY")

    img_flat = img_gray.reshape(1, -1) / 255.0

    pred_class = model.predict(img_flat)[0]
    gesture_name = label_map.get(pred_class, None)

    if gesture_name:
        st.success(f"### 🖐 Predicted Gesture: **{gesture_name}**")
    else:
        st.error(f"⚠️ Prediction not in label map (class {pred_class})")