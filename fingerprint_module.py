import cv2
import numpy as np
 
# Khởi tạo ORB detector
orb = cv2.ORB_create(nfeatures=1500)
 
def extract_fingerprint_features_file(file_path_or_stream):
    """
    Trích xuất đặc trưng vân tay bằng ORB (Oriented FAST and Rotated BRIEF)
    Hỗ trợ cả Flask upload stream và đường dẫn file.
    """
    try:
        # Đọc ảnh từ stream hoặc đường dẫn
        if hasattr(file_path_or_stream, "read"):
            file_bytes = np.frombuffer(file_path_or_stream.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(str(file_path_or_stream), cv2.IMREAD_GRAYSCALE)
 
        if img is None:
            print("❌ Không đọc được ảnh vân tay.")
            return None
 
        # Tăng tương phản để cải thiện nhận dạng
        img = cv2.equalizeHist(img)
 
        # Phát hiện keypoint và descriptor bằng ORB
        keypoints, descriptors = orb.detectAndCompute(img, None)
 
        if descriptors is None or len(descriptors) == 0:
            print("⚠️ Không tìm thấy đặc trưng vân tay.")
            return None
 
        # Trả về descriptor dưới dạng list (để lưu vào DB)
        return descriptors.tolist()
 
    except Exception as e:
        print(f"❌ Lỗi khi xử lý vân tay: {e}")
        return None
 
 
def compare_fingerprint(desc1, desc2):
    """
    So sánh hai tập đặc trưng vân tay bằng BFMatcher (Hamming distance)
    Trả về điểm tương đồng (0.0 → 1.0)
    """
    try:
        if not desc1 or not desc2:
            return 0.0
 
        d1 = np.array(desc1, dtype=np.uint8)
        d2 = np.array(desc2, dtype=np.uint8)
 
        if d1.ndim != 2 or d2.ndim != 2:
            return 0.0
        if d1.shape[1] != d2.shape[1]:
            return 0.0
 
        # Dùng Brute-Force Matcher
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(d1, d2)
        if len(matches) == 0:
            return 0.0
 
        # Tính số match "tốt" (Hamming distance nhỏ)
        GOOD_MATCH_THRESHOLD = 50
        good_matches = [m for m in matches if m.distance < GOOD_MATCH_THRESHOLD]
 
        min_keypoints = min(len(d1), len(d2))
        if min_keypoints == 0:
            return 0.0
 
        score = len(good_matches) / min_keypoints
        return float(np.clip(score, 0.0, 1.0))
 
    except Exception as e:
        print(f"❌ Lỗi khi so sánh vân tay: {e}")
        return 0.0