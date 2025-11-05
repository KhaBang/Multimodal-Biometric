import cv2
import numpy as np
from scipy import ndimage
import tempfile
import os
 
# ===== 1️⃣ Xây dựng bộ lọc Gabor bank =====
def build_gabor_filters():
    """Tạo một ngân hàng bộ lọc Gabor (nhiều hướng + tần số)."""
    filters = []
    ksize = 31  # kích thước kernel
    for theta in np.arange(0, np.pi, np.pi / 8):  # 8 góc xoay
        for freq in np.arange(0.1, 0.5, 0.1):     # 4 tần số
            kern = cv2.getGaborKernel(
                (ksize, ksize), sigma=4.0,
                theta=theta, lambd=10.0 * freq,
                gamma=0.5, psi=0, ktype=cv2.CV_32F
            )
            filters.append(kern)
    return filters
 
# chỉ tạo 1 lần khi load module
GABOR_FILTERS = build_gabor_filters()
 
# ===== 2️⃣ Trích xuất đặc trưng từ ảnh =====
def extract_gabor_features(img):
    """Trích xuất đặc trưng thống kê (mean, std) từ bộ lọc Gabor"""
    feats = []
    for kern in GABOR_FILTERS:
        fimg = cv2.filter2D(img, cv2.CV_8UC3, kern)
        feats.append(fimg.mean())
        feats.append(fimg.std())
    return feats  # độ dài vector = 64
 
# ===== 3️⃣ Trích xuất đặc trưng iris từ file =====
def extract_iris_features_file(path_or_stream):
    """
    Trích xuất đặc trưng mống mắt bằng Gabor Filter Bank
    Đầu vào: đường dẫn hoặc file stream (Flask upload)
    """
    temp_path = None
    try:
        # ---- Đọc ảnh từ stream hoặc file path ----
        if hasattr(path_or_stream, 'read'):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            tmp.write(path_or_stream.read())
            tmp.flush()
            tmp_path = tmp.name
            tmp.close()
            path = tmp_path
        else:
            path = str(path_or_stream)
 
        # ---- Đọc ảnh grayscale ----
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("❌ Không đọc được ảnh iris")
            return None
 
        # ---- Làm mịn ảnh ----
        img = cv2.medianBlur(img, 5)
 
        # ---- Phát hiện mống mắt bằng HoughCircles ----
        circles = cv2.HoughCircles(
            img, cv2.HOUGH_GRADIENT, 1, 50,
            param1=100, param2=30, minRadius=20, maxRadius=120
        )
        if circles is None:
            print("⚠️ Không phát hiện được mống mắt.")
            return None
 
        x, y, r = circles[0][0]
        x, y, r = int(x), int(y), int(r)
        iris = img[max(0, y - r): y + r, max(0, x - r): x + r]
 
        if iris.size == 0:
            print("⚠️ Ảnh iris rỗng.")
            return None
 
        iris = cv2.resize(iris, (128, 128))
 
        # ---- Trích xuất đặc trưng ----
        features = extract_gabor_features(iris)
        return list(features)
 
    except Exception as e:
        print(f"❌ Lỗi xử lý iris: {e}")
        return None
 
    finally:
        # ---- Xóa file tạm nếu có ----
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
 
# ===== 4️⃣ So sánh vector iris (Cosine similarity) =====
def compare_iris(v1, v2):
    """So sánh 2 vector đặc trưng iris bằng cosine similarity"""
    if v1 is None or v2 is None:
        return 0.0
    v1 = np.array(v1)
    v2 = np.array(v2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 0.0
    return float(np.dot(v1, v2) / denom)
 