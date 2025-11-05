from flask import Flask, render_template, request
import os
import sqlite3
import numpy as np

# --- import 4 modules ---
from biometric_modules.face_recognition_module import extract_face_features_file, compare_face
from biometric_modules.iris_recognition_module import extract_iris_features_file, compare_iris
from biometric_modules.fingerprint_module import extract_fingerprint_features_file, compare_fingerprint
from biometric_modules.voice_module import extract_voice_features_file, compare_voice
from biometric_modules.fusion_module import fuse_scores  # ✅ module gộp điểm

# --- Flask setup ---
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
DB_PATH = "biometric.db"

# --- Database setup ---
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        face TEXT,
        iris TEXT,
        finger TEXT,
        voice TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

# --- Insert new user ---
def insert_user(name, face, iris, finger, voice):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO users (name, face, iris, finger, voice) VALUES (?, ?, ?, ?, ?)",
        (name, str(face), str(iris), str(finger), str(voice)),
    )
    conn.commit()
    conn.close()

# --- Retrieve users ---
def get_all_users():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, name, face, iris, finger, voice FROM users")
    users = cur.fetchall()
    conn.close()
    return users

# ---------------------------
# ROUTE: HOME
# ---------------------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------------------
# ROUTE: REGISTER
# ---------------------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        face_file = request.files.get("face")
        iris_file = request.files.get("iris")
        finger_file = request.files.get("finger")
        voice_file = request.files.get("voice")

        # --- Trích xuất đặc trưng ---
        face_vec = extract_face_features_file(face_file.stream) if face_file else None
        iris_vec = extract_iris_features_file(iris_file.stream) if iris_file else None
        finger_vec = extract_fingerprint_features_file(finger_file.stream) if finger_file else None
        voice_vec = extract_voice_features_file(voice_file.stream) if voice_file else None

        # --- Lưu vào DB ---
        insert_user(name, face_vec, iris_vec, finger_vec, voice_vec)

        print(f"[REGISTER] User '{name}' added successfully.")
        return render_template("register_result.html", name=name)

    return render_template("register.html")

# ---------------------------
# ROUTE: VERIFY
# ---------------------------
@app.route("/verify", methods=["GET", "POST"])
def verify():
    if request.method == "POST":
        face_file = request.files.get("face")
        iris_file = request.files.get("iris")
        finger_file = request.files.get("finger")
        voice_file = request.files.get("voice")

        # --- Trích xuất đặc trưng ---
        face_vec = extract_face_features_file(face_file.stream) if face_file else None
        iris_vec = extract_iris_features_file(iris_file.stream) if iris_file else None
        finger_vec = extract_fingerprint_features_file(finger_file.stream) if finger_file else None
        voice_vec = extract_voice_features_file(voice_file.stream) if voice_file else None

        print("---- VERIFY DEBUG ----")
        print("Face vector:", "OK" if face_vec else "None")
        print("Iris vector:", "OK" if iris_vec else "None")
        print("Finger vector:", "OK" if finger_vec else "None")
        print("Voice vector:", "OK" if voice_vec else "None")
        print("-----------------------")

        # --- Lấy dữ liệu người dùng ---
        users = get_all_users()
        best_name = None
        best_score = 0.0

        for uid, name, f_str, i_str, fi_str, v_str in users:
            try:
                f_vec = eval(f_str) if f_str not in (None, "None") else None
                i_vec = eval(i_str) if i_str not in (None, "None") else None
                fi_vec = eval(fi_str) if fi_str not in (None, "None") else None
                v_vec = eval(v_str) if v_str not in (None, "None") else None

                s_face = compare_face(face_vec, f_vec) if face_vec and f_vec else 0
                s_iris = compare_iris(iris_vec, i_vec) if iris_vec and i_vec else 0
                s_finger = compare_fingerprint(finger_vec, fi_vec) if finger_vec and fi_vec else 0
                s_voice = compare_voice(voice_vec, v_vec) if voice_vec and v_vec else 0

                # --- Fusion tổng điểm ---
                score = fuse_scores(s_face, s_iris, s_finger, s_voice)
                print(f"[COMPARE] {name}: Face={s_face:.2f}, Iris={s_iris:.2f}, Finger={s_finger:.2f}, Voice={s_voice:.2f}, Total={score:.2f}")

                if score > best_score:
                    best_score = score
                    best_name = name
            except Exception as e:
                print(f"Error comparing {name}: {e}")

        # --- Kết quả ---
        matched = best_score >= 0.85  # Ngưỡng khớp
        return render_template("verify_result.html", matched=matched, name=best_name, score=best_score)

    return render_template("verify.html")

# ---------------------------
# RUN SERVER
# ---------------------------
if __name__ == "__main__":
    print("✅ Flask app is running at http://127.0.0.1:5000")
    app.run(debug=True)
