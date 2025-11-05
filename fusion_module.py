# biometric_modules/fusion_module.py
import numpy as np

def fuse_scores(s_face, s_iris, s_finger, s_voice, weights=None):
    """
    Hàm hợp nhất (fusion) điểm sinh trắc học từ 4 mô-đun:
    - s_face, s_iris, s_finger, s_voice: các điểm tương đồng (0–1)
    - weights: danh sách [w_face, w_iris, w_finger, w_voice]

    Trả về: điểm tổng hợp (float)
    """
    if weights is None:
        # Mặc định trọng số cao hơn cho khuôn mặt
        weights = [0.4, 0.2, 0.2, 0.2]

    scores = np.array([s_face, s_iris, s_finger, s_voice], dtype=float)
    weights = np.array(weights, dtype=float)

    # Thay NaN = 0 để tránh lỗi tính toán
    scores = np.nan_to_num(scores)

    # Chuẩn hóa nếu tổng trọng số không bằng 1
    if weights.sum() != 1:
        weights = weights / weights.sum()

    fused = float(np.dot(scores, weights))
    return fused
