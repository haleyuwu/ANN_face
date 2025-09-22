import os, io, base64, pickle
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from datetime import datetime

app = Flask(__name__)

# --- Paths ---
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Load model & labels (model.h5, labels.pkl nằm cùng thư mục app.py) ---
model = tf.keras.models.load_model('model.h5')
with open('labels.pkl', 'rb') as f:
    LABELS = pickle.load(f)  # ví dụ ['ThaiHa', 'VanNam'] theo đúng thứ tự output

# --- Face detector ---
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

IMG_SIZE = (60, 60)

def recognize_faces_on_bgr(bgr_img):
    """Detect + predict, trả về list (x,y,w,h,label,score)"""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    results = []

    for (x, y, w, h) in faces:
        face = bgr_img[y:y+h, x:x+w]
        face = cv2.resize(face, IMG_SIZE)
        xinp = np.expand_dims(face / 255.0, axis=0)
        probs = model.predict(xinp, verbose=0)[0]
        idx = int(np.argmax(probs))
        label = LABELS[idx]
        score = float(probs[idx])
        results.append((x, y, w, h, label, score))
    return results

def draw_boxes(bgr_img, dets):
    for (x, y, w, h, label, score) in dets:
        cv2.rectangle(bgr_img, (x, y), (x+w, y+h), (0, 200, 0), 2)
        txt = f"{label} ({score:.2f})"
        cv2.putText(bgr_img, txt, (x, y-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2)
    return bgr_img

# =================== Routes ===================

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

# Multi-upload ảnh -> trả danh sách ảnh đã vẽ box
@app.route('/upload', methods=['POST'])
def upload():
    files = request.files.getlist('images')
    if not files:
        return jsonify({"error": "No files"}), 400

    out_urls = []
    for f in files:
        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{f.filename}"
        path = os.path.join(UPLOAD_FOLDER, filename)
        f.save(path)

        bgr = cv2.imread(path)
        dets = recognize_faces_on_bgr(bgr)
        bgr = draw_boxes(bgr, dets)

        out_name = "result_" + filename
        out_path = os.path.join(UPLOAD_FOLDER, out_name)
        cv2.imwrite(out_path, bgr)
        out_urls.append("/" + out_path.replace("\\", "/"))

    return jsonify({"results": out_urls})

# Webcam frame (dataURL base64) -> trả JSON box & label để vẽ trên canvas
@app.route('/api/predict_frame', methods=['POST'])
def predict_frame():
    data_url = request.json.get("image")
    if not data_url:
        return jsonify({"faces": []})

    # decode dataURL -> BGR
    header, b64data = data_url.split(',', 1)
    img_bytes = base64.b64decode(b64data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    dets = recognize_faces_on_bgr(bgr)
    faces = [{"x": int(x), "y": int(y), "w": int(w), "h": int(h),
              "label": label, "score": round(score, 3)}
             for (x, y, w, h, label, score) in dets]
    return jsonify({"faces": faces})

if __name__ == '__main__':
    # Tối giản log CUDA cho gọn: chạy CPU
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    app.run(debug=True)
