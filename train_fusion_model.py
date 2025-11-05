import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib
import os

def generate_fake_data(num_samples=200):
    """
    Tạo dữ liệu giả lập để train mô hình Fusion.
    Mô hình sẽ nhận 4 đầu vào: [face_score, iris_score, finger_score, voice_score]
    và dự đoán 1 (Match) hoặc 0 (No Match).
    """
    X = []
    y = []

    # --- Tạo các ca "Match" (y = 1) ---
    # Điểm số của 4 module đều cao
    for _ in range(num_samples):
        scores = [
            np.random.uniform(0.85, 1.0),  # face
            np.random.uniform(0.80, 1.0),  # iris
            np.random.uniform(0.85, 1.0),  # finger
            np.random.uniform(0.75, 1.0)   # voice
        ]
        X.append(scores)
        y.append(1)

    # --- Tạo các ca "No Match" (y = 0) ---
    # Điểm số của 4 module đều thấp
    for _ in range(num_samples):
        scores = [
            np.random.uniform(0.1, 0.4),   # face
            np.random.uniform(0.1, 0.5),   # iris
            np.random.uniform(0.1, 0.4),   # finger
            np.random.uniform(0.1, 0.5)    # voice
        ]
        X.append(scores)
        y.append(0)

    # --- Tạo các ca "Imposter" (y = 0) ---
    # Giả mạo: 1-2 module điểm cao, nhưng còn lại thấp
    for _ in range(num_samples // 2):
        scores = [
            np.random.uniform(0.9, 1.0),   # face (cao)
            np.random.uniform(0.1, 0.3),   # iris (thấp)
            np.random.uniform(0.1, 0.4),   # finger (thấp)
            np.random.uniform(0.8, 0.9)    # voice (cao)
        ]
        X.append(scores)
        y.append(0)
        
    for _ in range(num_samples // 2):
        scores = [
            np.random.uniform(0.1, 0.3),   # face (thấp)
            np.random.uniform(0.9, 1.0),   # iris (cao)
            np.random.uniform(0.8, 0.9),   # finger (cao)
            np.random.uniform(0.1, 0.3)    # voice (thấp)
        ]
        X.append(scores)
        y.append(0)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    print("🧠 Bắt đầu tạo dữ liệu huấn luyện giả lập...")
    X_train, y_train = generate_fake_data(num_samples=500)
    
    print(f"Tạo xong {len(X_train)} mẫu dữ liệu.")
    
    # --- Huấn luyện mô hình ---
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    print("✅ Huấn luyện mô hình thành công!")
    
    # In ra các trọng số mà model học được (để tham khảo)
    print(f"Trọng số (coefficients) model học được: {model.coef_}")
    
    # --- Lưu mô hình ---
    # Lấy đường dẫn của thư mục chứa file script này
    script_dir = os.path.dirname(__file__) 
    # Lưu file model vào CÙNG thư mục
    model_filename = os.path.join(script_dir, "fusion_model.joblib") 
    
    joblib.dump(model, model_filename)
    
    print(f"🚀 Đã lưu mô hình vào file: {model_filename}")