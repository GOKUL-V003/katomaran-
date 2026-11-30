"""Face alignment to the ArcFace 112x112 template, and a crop quality score."""
import cv2
import numpy as np

# Landmark positions ArcFace models were trained with (InsightFace's arcface_dst).
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
_DST_64 = ARCFACE_DST.astype(np.float64)
_MU_D_112 = _DST_64.mean(0)
_D_112 = _DST_64 - _MU_D_112

GOOD_FACE_PX = 80  # face size (short side) that scores 1.0
SHARP_LAPLACIAN_VAR = 100.0  # Laplacian variance of the aligned crop that scores 1.0


def similarity_transform(src, dst):
    """Closed-form 2D Procrustes similarity transform (rotation + uniform scale + translation)."""
    src = np.asarray(src, np.float64)
    if dst is ARCFACE_DST:
        mu_d, d = _MU_D_112, _D_112
    else:
        dst = np.asarray(dst, np.float64)
        mu_d = dst.mean(0)
        d = dst - mu_d
    mu_s = src.mean(0)
    s = src - mu_s
    var_s = (s * s).sum()
    if var_s < 1e-12:
        return np.array([[1.0, 0.0, mu_d[0] - mu_s[0]], [0.0, 1.0, mu_d[1] - mu_s[1]]], dtype=np.float32)

    # 2x2 cross-covariance M = d^T @ s; optimal 2D rotation maximizes trace(R @ M)
    m = d.T @ s
    a = m[0, 0] + m[1, 1]
    b = m[1, 0] - m[0, 1]
    norm = float(np.hypot(a, b))
    if norm < 1e-12:
        c, sn = 1.0, 0.0
    else:
        c, sn = a / norm, b / norm
    r = np.array([[c, -sn], [sn, c]], dtype=np.float64)
    scale = norm / var_s
    t = mu_d - scale * (r @ mu_s)
    return np.array([[scale * c, -scale * sn, t[0]], [scale * sn, scale * c, t[1]]], dtype=np.float32)


def align_face(frame, det, size=112):
    """Warp the face so its 5 landmarks land on the ArcFace template."""
    dst = ARCFACE_DST if size == 112 else ARCFACE_DST * (size / 112.0)
    m = similarity_transform(det.kps, dst)
    return cv2.warpAffine(frame, m, (size, size), borderValue=0)


def frontalness(kps):
    """1.0 when the nose sits midway between the eyes, towards 0 as the head turns side-on."""
    le, re, nose = kps[0], kps[1], kps[2]
    axis = re - le
    eye_dist = float(np.hypot(axis[0], axis[1]))
    if eye_dist < 1e-6:
        return 0.0
    along = float(((nose[0] - le[0]) * axis[0] + (nose[1] - le[1]) * axis[1]) / eye_dist)
    left, right = along, eye_dist - along
    if left <= 0 or right <= 0:
        return 0.0
    return min(left, right) / max(left, right)


def sharpness(aligned):
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    return min(1.0, cv2.Laplacian(gray, cv2.CV_64F).var() / SHARP_LAPLACIAN_VAR)


def pre_quality(det):
    """Cheap upper bound on face_quality that avoids warpAffine and Laplacian on poor detections."""
    size = min(1.0, det.size / GOOD_FACE_PX)
    return min(det.score, size, frontalness(det.kps))


def face_quality(det, aligned):
    """Lowest of detector score, size, sharpness and frontalness, each in [0, 1]."""
    return min(pre_quality(det), sharpness(aligned))
