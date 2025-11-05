import numpy as np

import librosa

from fastdtw import fastdtw  # So sánh chuỗi đặc trưng bằng Dynamic Time Warping

from scipy.spatial.distance import euclidean
 
def extract_voice_features_file(path_or_stream):

    """

    Trích xuất đặc trưng âm thanh (MFCC) từ file .wav / .mp3

    Hỗ trợ cả Flask upload (stream) và file path.

    """

    try:

        # Đọc file âm thanh

        if hasattr(path_or_stream, 'read'):

            y, sr = librosa.load(path_or_stream, sr=None, mono=True)

        else:

            y, sr = librosa.load(str(path_or_stream), sr=None, mono=True)
 
        # Cắt đoạn tối đa 5 giây để giảm nhiễu

        if len(y) > sr * 5:

            y = y[:sr * 5]
 
        # Chuẩn hóa âm lượng

        y = librosa.util.normalize(y)
 
        # Trích xuất MFCC

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

        # Tính trung bình theo thời gian để ra vector đặc trưng

        feature_vector = np.mean(mfcc, axis=1)

        return feature_vector.tolist()
 
    except Exception as e:

        print(f"❌ Lỗi khi trích xuất voice feature: {e}")

        return None
 
 
def compare_voice(v1, v2):

    """

    So sánh hai vector đặc trưng giọng nói bằng Cosine Similarity hoặc DTW

    (Tùy vào độ dài dữ liệu).

    """

    if v1 is None or v2 is None:

        return 0.0
 
    try:

        v1 = np.array(v1)

        v2 = np.array(v2)
 
        # Nếu chiều dài tương đương -> dùng cosine similarity

        if len(v1) == len(v2):

            denom = np.linalg.norm(v1) * np.linalg.norm(v2)

            if denom == 0:

                return 0.0

            sim = float(np.dot(v1, v2) / denom)

            return sim
 
        # Nếu khác chiều dài -> dùng fastdtw (Dynamic Time Warping)

        distance, _ = fastdtw(v1.reshape(-1, 1), v2.reshape(-1, 1), dist=euclidean)

        sim = 1 / (1 + distance)  # chuẩn hóa về [0,1]

        return sim
 
    except Exception as e:

        print(f"❌ Lỗi khi so sánh giọng nói: {e}")

        return 0.0

 