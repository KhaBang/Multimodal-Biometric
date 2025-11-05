from deepface import DeepFace
import numpy as np
import cv2
import tempfile
import os # <-- Thêm thư viện os

# Extract face embeddings
def extract_face_features_file(file_stream):
    """
    HÀM NÀY PHẢI CÓ TÊN CHÍNH XÁC NHƯ THẾ NÀY
    """
    temp = None # Khởi tạo temp
    try:
        # Read stream to temp file because DeepFace expects a path
        data = file_stream.read()
        
        # Tạo file temp
        temp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        temp.write(data)
        temp.flush()
        temp_path = temp.name # Lấy đường dẫn
        temp.close() # Đóng file để DeepFace có thể mở

        # Represent returns embedding vector
        result = DeepFace.represent(
            img_path=temp_path,
            model_name="ArcFace",          # Dùng model mạnh hơn
            detector_backend="retinaface",
            enforce_detection=True       # Bắt buộc tìm thấy mặt
        )

        # DeepFace 0.0.79 trả về dict, các bản cũ hơn trả về list
        if isinstance(result, list) and len(result) > 0:
            embedding = result[0]["embedding"]
        elif isinstance(result, dict) and "embedding" in result:
             embedding = result["embedding"]
        else:
            print("Face extract error: No face detected or unexpected result format.")
            embedding = None
        
        return embedding

    except Exception as e:
        print(f"Face extract error: {e}")
        return None
    
    finally:
        # Đảm bảo file temp luôn được xóa
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def compare_face(vec1, vec2):
    # Hàm này đã dùng Cosine Similarity, vốn đã rất tốt
    if vec1 is None or vec2 is None:
        return 0.0
    v1 = np.array(vec1); v2 = np.array(vec2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom == 0:
        return 0.0
    return float(np.dot(v1, v2) / denom)