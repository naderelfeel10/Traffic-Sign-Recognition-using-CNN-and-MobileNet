import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image

# ===== إعداد الصفحة =====
st.set_page_config(page_title="Traffic Sign Classifier", page_icon="🚦")
st.title("🚦 Traffic Sign Classification App")
st.write("ارفع صورة لإشارة مرور والموديل هيحاول يتعرف عليها 👇")

# ===== تحميل الموديل =====
@st.cache_resource
def load_model():
    model_path = r"D:\DeepLearning\Keras\Traffic_sign_recognition\check_points\cnn_checkpoint.keras"
    model = keras.models.load_model(model_path)
    return model

model = load_model()

# ===== قاموس الفئات =====
classes = { 0:'Speed limit (20km/h)',
            1:'Speed limit (30km/h)', 
            2:'Speed limit (50km/h)', 
            3:'Speed limit (60km/h)', 
            4:'Speed limit (70km/h)', 
            5:'Speed limit (80km/h)', 
            6:'End of speed limit (80km/h)', 
            7:'Speed limit (100km/h)', 
            8:'Speed limit (120km/h)', 
            9:'No passing', 
            10:'No passing veh over 3.5 tons', 
            11:'Right-of-way at intersection', 
            12:'Priority road', 
            13:'Yield', 
            14:'Stop', 
            15:'No vehicles', 
            16:'Veh > 3.5 tons prohibited', 
            17:'No entry', 
            18:'General caution', 
            19:'Dangerous curve left', 
            20:'Dangerous curve right', 
            21:'Double curve', 
            22:'Bumpy road', 
            23:'Slippery road', 
            24:'Road narrows on the right', 
            25:'Road work', 
            26:'Traffic signals', 
            27:'Pedestrians', 
            28:'Children crossing', 
            29:'Bicycles crossing', 
            30:'Beware of ice/snow',
            31:'Wild animals crossing', 
            32:'End speed + passing limits', 
            33:'Turn right ahead', 
            34:'Turn left ahead', 
            35:'Ahead only', 
            36:'Go straight or right', 
            37:'Go straight or left', 
            38:'Keep right', 
            39:'Keep left', 
            40:'Roundabout mandatory', 
            41:'End of no passing', 
            42:'End no passing veh > 3.5 tons' }

# ===== رفع الصورة =====
uploaded_file = st.file_uploader("📁 اختار صورة", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="📸 الصورة اللي رفعتها", use_column_width=True)

    # ===== preprocessing زي preprocess_CNN =====
    img_resized = image.resize((64, 64))  # نفس حجم الموديل
    img_array = np.array(img_resized).astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ===== التنبؤ =====
    pred = model.predict(img_array)
    class_index = np.argmax(pred, axis=1)[0]
    confidence = np.max(pred) * 100

    st.success(f"✅ التنبؤ: **{classes[class_index]}** ({confidence:.2f}% ثقة)")
