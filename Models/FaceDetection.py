# Face Detection Using Viola Jones Algorithm
"""
Viola-Jones Algorithm Implementation for Balaclava Face Detection
=================================================================
This module implements the core Viola-Jones algorithm from scratch,
demonstrating the key stages:
  1. Integral Image (summed area table)
  2. Haar-like features
  3. AdaBoost weak classifier training
  4. Cascade classifier structure

For production balaclava detection, we also include a hybrid approach
using OpenCV's Haar cascade (pre-trained on full/partial faces) as a
practical fallback, since training a full balaclava-specific cascade
requires a large labelled dataset.
"""

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import time


# ---------------------------------------------------------------------------
# Stage 1 – Integral Image
# ---------------------------------------------------------------------------

def compute_integral_image(image: np.ndarray) -> np.ndarray:
    """
    Build the summed-area table (integral image) from a grayscale image.

    ii[y, x] = sum of all pixels in the rectangle (0,0) -> (x-1, y-1).

    Using numpy's cumsum gives O(WH) time instead of O(WH * window²).
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.astype(np.float64).cumsum(axis=0).cumsum(axis=1)


def rectangle_sum(ii: np.ndarray, r: int, c: int, h: int, w: int) -> float:
    """
    Sum pixels inside rectangle [r, c, r+h, c+w] using the integral image.
    Uses the classic four-corner formula:
        A - B - C + D
    where A = bottom-right, B = top-right, C = bottom-left, D = top-left.
    """
    r2, c2 = r + h - 1, c + w - 1

    A = ii[r2, c2]
    B = ii[r - 1, c2] if r > 0 else 0.0
    C = ii[r2, c - 1] if c > 0 else 0.0
    D = ii[r - 1, c - 1] if (r > 0 and c > 0) else 0.0

    return A - B - C + D


# ---------------------------------------------------------------------------
# Stage 2 – Haar-like Features
# ---------------------------------------------------------------------------

@dataclass
class HaarFeature:
    """
    A single Haar-like feature defined by two or three rectangles.
    
    Feature types (VJ paper notation):
      'H2' – two horizontal regions  (edge detector, horizontal)
      'V2' – two vertical   regions  (edge detector, vertical)
      'H3' – three horizontal bands  (line detector)
      'V3' – three vertical   bands  (line detector)
      'D4' – 2x2 diagonal    regions (centre-surround)
    """
    feature_type: str   # 'H2' | 'V2' | 'H3' | 'V3' | 'D4'
    row: int            # top-left row of bounding box
    col: int            # top-left col of bounding box
    height: int
    width: int

    def compute(self, ii: np.ndarray) -> float:
        r, c, h, w = self.row, self.col, self.height, self.width

        if self.feature_type == 'H2':
            # left half – right half
            half_w = w // 2
            left  = rectangle_sum(ii, r, c,          h, half_w)
            right = rectangle_sum(ii, r, c + half_w, h, half_w)
            return left - right

        elif self.feature_type == 'V2':
            # top half – bottom half
            half_h = h // 2
            top    = rectangle_sum(ii, r,          c, half_h, w)
            bottom = rectangle_sum(ii, r + half_h, c, half_h, w)
            return top - bottom

        elif self.feature_type == 'H3':
            # left – centre + right (line in middle)
            third_w = w // 3
            left   = rectangle_sum(ii, r, c,             h, third_w)
            centre = rectangle_sum(ii, r, c + third_w,   h, third_w)
            right  = rectangle_sum(ii, r, c + 2*third_w, h, third_w)
            return left - centre + right

        elif self.feature_type == 'V3':
            third_h = h // 3
            top    = rectangle_sum(ii, r,             c, third_h, w)
            mid    = rectangle_sum(ii, r + third_h,   c, third_h, w)
            bot    = rectangle_sum(ii, r + 2*third_h, c, third_h, w)
            return top - mid + bot

        elif self.feature_type == 'D4':
            # diagonal checkerboard: (TL + BR) – (TR + BL)
            half_h, half_w = h // 2, w // 2
            tl = rectangle_sum(ii, r,          c,          half_h, half_w)
            tr = rectangle_sum(ii, r,          c + half_w, half_h, half_w)
            bl = rectangle_sum(ii, r + half_h, c,          half_h, half_w)
            br = rectangle_sum(ii, r + half_h, c + half_w, half_h, half_w)
            return (tl + br) - (tr + bl)

        return 0.0


def enumerate_haar_features(win_h: int = 24, win_w: int = 24) -> List[HaarFeature]:
    """
    Generate all valid Haar features for a given detection window size.
    A 24×24 window yields ~160 000 features (as in the VJ paper).
    """
    features = []
    types_and_min = [
        ('H2', 1, 2), ('V2', 2, 1),
        ('H3', 1, 3), ('V3', 3, 1),
        ('D4', 2, 2),
    ]
    for ftype, min_h, min_w in types_and_min:
        for h in range(min_h, win_h + 1, min_h):
            for w in range(min_w, win_w + 1, min_w):
                for r in range(0, win_h - h + 1):
                    for c in range(0, win_w - w + 1):
                        features.append(HaarFeature(ftype, r, c, h, w))
    return features


# ---------------------------------------------------------------------------
# Stage 3 – AdaBoost Weak Classifier
# ---------------------------------------------------------------------------

@dataclass
class WeakClassifier:
    """
    A decision stump trained on a single Haar feature.
    Classifies a window as face (1) or non-face (-1).
    """
    feature: HaarFeature
    threshold: float
    polarity: int        # +1 or -1
    alpha: float = 0.0   # weight in the strong classifier

    def predict(self, ii: np.ndarray) -> int:
        value = self.feature.compute(ii)
        if self.polarity * value < self.polarity * self.threshold:
            return 1
        return -1


def train_weak_classifier(
    feature: HaarFeature,
    integral_images: List[np.ndarray],
    labels: np.ndarray,
    weights: np.ndarray,
) -> Tuple[WeakClassifier, float]:
    """
    Find the optimal threshold and polarity for one Haar feature using
    weighted error minimisation (the inner loop of AdaBoost).

    Returns (classifier, weighted_error).
    """
    n = len(integral_images)
    values = np.array([feature.compute(ii) for ii in integral_images])

    # Sort by feature value to scan thresholds efficiently
    sorted_idx = np.argsort(values)
    sorted_vals = values[sorted_idx]
    sorted_lbls = labels[sorted_idx]
    sorted_wts  = weights[sorted_idx]

    # Running sums of weights for positives / negatives
    total_pos = weights[labels == 1].sum()
    total_neg = weights[labels == -1].sum()

    cum_pos = np.cumsum(sorted_wts * (sorted_lbls == 1))
    cum_neg = np.cumsum(sorted_wts * (sorted_lbls == -1))

    # Error for both polarities at each threshold position
    err_pol1 = cum_pos + (total_neg - cum_neg)       # polarity = +1
    err_pol2 = cum_neg + (total_pos - cum_pos)       # polarity = -1

    best_err = np.inf
    best_thresh = 0.0
    best_polarity = 1

    for i in range(n):
        for pol, err_arr in [(1, err_pol1), (-1, err_pol2)]:
            if err_arr[i] < best_err:
                best_err = err_arr[i]
                # Threshold sits between current and next value
                if i < n - 1:
                    best_thresh = (sorted_vals[i] + sorted_vals[i + 1]) / 2
                else:
                    best_thresh = sorted_vals[i] + 1
                best_polarity = pol

    clf = WeakClassifier(feature, best_thresh, best_polarity)
    return clf, best_err


def adaboost_train(
    integral_images: List[np.ndarray],
    labels: np.ndarray,
    features: List[HaarFeature],
    n_estimators: int = 10,
) -> List[WeakClassifier]:
    """
    Run AdaBoost for n_estimators rounds.

    Each round:
      1. Train a weak classifier on every candidate feature.
      2. Pick the one with the lowest weighted error.
      3. Compute its weight alpha.
      4. Update sample weights (upweight misclassified examples).

    Returns a list of weighted WeakClassifiers.
    """
    n = len(integral_images)
    pos_count = (labels == 1).sum()
    neg_count = (labels == -1).sum()

    # Initialise weights uniformly within each class
    weights = np.where(labels == 1,
                       1 / (2 * pos_count),
                       1 / (2 * neg_count)).astype(float)

    strong_clf = []

    for t in range(n_estimators):
        weights /= weights.sum()   # normalise

        best_clf = None
        best_err = np.inf

        for feature in features:
            clf, err = train_weak_classifier(feature, integral_images, labels, weights)
            if err < best_err:
                best_err = err
                best_clf = clf

        # Clip error to avoid log(0)
        eps = 1e-10
        best_err = np.clip(best_err, eps, 1 - eps)

        # Classifier weight
        alpha = 0.5 * np.log((1 - best_err) / best_err)
        best_clf.alpha = alpha

        # Update sample weights
        preds = np.array([best_clf.predict(ii) for ii in integral_images])
        weights *= np.exp(-alpha * labels * preds)

        strong_clf.append(best_clf)
        print(f"  [AdaBoost] Round {t+1}/{n_estimators} | "
              f"error={best_err:.4f} | alpha={alpha:.4f}")

    return strong_clf


# ---------------------------------------------------------------------------
# Stage 4 – Cascade Classifier
# ---------------------------------------------------------------------------

@dataclass
class CascadeStage:
    """One stage in the cascade: a strong classifier with a rejection threshold."""
    classifiers: List[WeakClassifier]
    threshold: float    # strong classifier score below this → reject

    def predict(self, ii: np.ndarray) -> Tuple[bool, float]:
        """Return (passes_stage, score)."""
        score = sum(wc.alpha * wc.predict(ii) for wc in self.classifiers)
        return score >= self.threshold, score


@dataclass
class CascadeClassifier:
    """
    Viola-Jones attentional cascade.
    A window must pass every stage to be classified as a face.
    """
    stages: List[CascadeStage] = field(default_factory=list)

    def predict(self, ii: np.ndarray) -> bool:
        for stage in self.stages:
            passes, _ = stage.predict(ii)
            if not passes:
                return False          # early exit – non-face
        return True


# ---------------------------------------------------------------------------
# Detection (sliding window + image pyramid)
# ---------------------------------------------------------------------------

def detect_objects(
    image: np.ndarray,
    cascade: CascadeClassifier,
    win_size: Tuple[int, int] = (24, 24),
    scale_factor: float = 1.2,
    step_ratio: float = 0.1,
    min_neighbours: int = 3,
) -> List[Tuple[int, int, int, int]]:
    """
    Slide the detection window across an image pyramid.

    Returns a list of (x, y, w, h) bounding boxes after NMS grouping.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    win_h, win_w = win_size

    detections = []
    scale = 1.0
    h0, w0 = gray.shape

    while True:
        scaled_h = int(h0 / scale)
        scaled_w = int(w0 / scale)
        if scaled_h < win_h or scaled_w < win_w:
            break

        resized = cv2.resize(gray, (scaled_w, scaled_h))
        ii = compute_integral_image(resized)

        step = max(1, int(win_w * step_ratio))

        for r in range(0, scaled_h - win_h + 1, step):
            for c in range(0, scaled_w - win_w + 1, step):
                # Extract the window's sub-integral-image
                win_ii = _extract_window_ii(ii, r, c, win_h, win_w)
                if cascade.predict(win_ii):
                    # Map back to original image coordinates
                    x = int(c * scale)
                    y = int(r * scale)
                    bw = int(win_w * scale)
                    bh = int(win_h * scale)
                    detections.append((x, y, bw, bh))

        scale *= scale_factor

    # Group overlapping detections (like OpenCV's groupRectangles)
    return _group_rectangles(detections, min_neighbours)


def _extract_window_ii(
    ii: np.ndarray, r: int, c: int, h: int, w: int
) -> np.ndarray:
    """
    Crop the integral image patch for a detection window,
    offset so that (0,0) is the top-left of the window.
    """
    sub = ii[r:r + h, c:c + w].copy()
    # Subtract the top-left corner so rectangle_sum works locally
    top    = ii[r - 1, c:c + w] if r > 0 else 0.0
    left   = ii[r:r + h, c - 1][:, np.newaxis] if c > 0 else 0.0
    corner = ii[r - 1, c - 1] if (r > 0 and c > 0) else 0.0
    sub = sub - top - left + corner
    return sub


def _group_rectangles(
    rects: List[Tuple[int, int, int, int]], min_neighbours: int
) -> List[Tuple[int, int, int, int]]:
    """Simple grouping via OpenCV's built-in function."""
    if not rects:
        return []
    rects_array = np.array([[x, y, x + w, y + h] for x, y, w, h in rects])
    grouped, _ = cv2.groupRectangles(
        [list(r) for r in rects] + [list(r) for r in rects],
        min_neighbours, 0.2
    )
    if grouped is None or len(grouped) == 0:
        return []
    return [(x, y, w, h) for x, y, w, h in grouped]


# ---------------------------------------------------------------------------
# Hybrid approach: OpenCV Haar cascade for practical balaclava detection
# ---------------------------------------------------------------------------

class BalaclavadDetector:
    """
    Practical balaclava face detector using OpenCV's pre-trained Haar
    cascades (frontal + profile face) as a base, with added heuristics
    for partially-occluded faces (eyes region only visible).

    In a real production system you would:
      1. Collect ~10 000 balaclava positive samples + ~30 000 negatives.
      2. Run opencv_traincascade to produce a balaclava-specific .xml.
      3. Load that cascade here instead of the generic face ones.
    """

    def __init__(self):
        self.frontal_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_profileface.xml'
        )

    def detect(
        self,
        image: np.ndarray,
        scale_factor: float = 1.1,
        min_neighbours: int = 4,
        min_size: Tuple[int, int] = (30, 30),
    ) -> List[dict]:
        """
        Detect faces in balaclava images.

        Strategy:
          - Run frontal face detector (catches full-face views).
          - Run eye-only detector on regions with no frontal match
            (balaclavas hide mouth/nose but often expose the eyes).
          - Run profile detector for side views.

        Returns list of dicts: {x, y, w, h, type}.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray = cv2.equalizeHist(gray)   # normalise lighting

        results = []

        # --- Frontal faces ---
        frontal = self.frontal_cascade.detectMultiScale(
            gray, scaleFactor=scale_factor,
            minNeighbors=min_neighbours, minSize=min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(frontal):
            for (x, y, w, h) in frontal:
                results.append({'x': x, 'y': y, 'w': w, 'h': h,
                                 'type': 'frontal'})

        # --- Eye-region scan (balaclava-specific heuristic) ---
        # Search the upper half of the image for eye pairs
        upper = gray[:gray.shape[0] // 2, :]
        eyes = self.eye_cascade.detectMultiScale(
            upper, scaleFactor=1.05,
            minNeighbors=3, minSize=(15, 15)
        )
        if len(eyes) >= 2:
            # Pair up eyes and estimate a face bounding box around them
            for i in range(len(eyes)):
                for j in range(i + 1, len(eyes)):
                    ex1, ey1, ew1, eh1 = eyes[i]
                    ex2, ey2, ew2, eh2 = eyes[j]
                    cx1, cy1 = ex1 + ew1 // 2, ey1 + eh1 // 2
                    cx2, cy2 = ex2 + ew2 // 2, ey2 + eh2 // 2
                    eye_dist = abs(cx1 - cx2)
                    # Eyes should be roughly on the same horizontal line
                    if abs(cy1 - cy2) < 0.3 * eye_dist and eye_dist > 20:
                        face_x = min(cx1, cx2) - int(0.3 * eye_dist)
                        face_y = min(cy1, cy2) - int(0.6 * eye_dist)
                        face_w = eye_dist + int(0.6 * eye_dist)
                        face_h = int(2.2 * eye_dist)
                        face_x = max(0, face_x)
                        face_y = max(0, face_y)
                        results.append({
                            'x': face_x, 'y': face_y,
                            'w': face_w, 'h': face_h,
                            'type': 'balaclava_eyes'
                        })

        # --- Profile faces ---
        profile = self.profile_cascade.detectMultiScale(
            gray, scaleFactor=scale_factor,
            minNeighbors=min_neighbours, minSize=min_size
        )
        if len(profile):
            for (x, y, w, h) in profile:
                results.append({'x': x, 'y': y, 'w': w, 'h': h,
                                 'type': 'profile'})

        return results

    def draw_detections(self, image: np.ndarray, detections: List[dict]) -> np.ndarray:
        """Draw coloured bounding boxes on a copy of the image."""
        colours = {
            'frontal':        (0, 255, 0),
            'balaclava_eyes': (0, 165, 255),
            'profile':        (255, 0, 0),
        }
        out = image.copy()
        for det in detections:
            x, y, w, h = det['x'], det['y'], det['w'], det['h']
            colour = colours.get(det['type'], (255, 255, 0))
            cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
            cv2.putText(out, det['type'], (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        return out


# ---------------------------------------------------------------------------
# Demo / usage example
# ---------------------------------------------------------------------------

def demo_from_scratch_vj(image_path: Optional[str] = None):
    """
    Demonstrate the from-scratch VJ pipeline on a small toy dataset.
    Training on real images requires thousands of samples; this shows
    the mechanics with a synthetic 24×24 example.
    """
    print("=" * 60)
    print("Viola-Jones: From-Scratch Demo (synthetic data)")
    print("=" * 60)

    WIN = 24
    # Synthetic 'face' patch: bright centre (eyes/forehead region)
    face_patch = np.zeros((WIN, WIN), dtype=np.uint8)
    face_patch[4:10, 4:10] = 200    # left eye region
    face_patch[4:10, 14:20] = 200   # right eye region
    face_patch[14:20, 8:16] = 150   # mouth region

    # Synthetic 'non-face' patch: uniform noise
    rng = np.random.default_rng(42)
    nf1 = rng.integers(50, 200, (WIN, WIN), dtype=np.uint8)
    nf2 = rng.integers(0, 100, (WIN, WIN), dtype=np.uint8)

    images = [face_patch, nf1, nf2]
    labels = np.array([1, -1, -1])

    print("Building integral images…")
    iis = [compute_integral_image(img) for img in images]

    print("Enumerating Haar features (24×24 window)…")
    t0 = time.time()
    features = enumerate_haar_features(WIN, WIN)
    print(f"  {len(features):,} features in {time.time()-t0:.2f}s")

    print("Running AdaBoost (5 rounds on toy data)…")
    strong_clf = adaboost_train(iis, labels, features, n_estimators=5)

    print(f"\nTrained {len(strong_clf)} weak classifiers")
    for i, wc in enumerate(strong_clf):
        print(f"  [{i}] type={wc.feature.feature_type} "
              f"thresh={wc.threshold:.2f} pol={wc.polarity} alpha={wc.alpha:.4f}")

    # Build a single-stage cascade
    stage = CascadeStage(classifiers=strong_clf, threshold=0.0)
    cascade = CascadeClassifier(stages=[stage])

    print("\nPredictions on training samples:")
    for img, ii, lbl in zip(images, iis, labels):
        pred = "FACE" if cascade.predict(ii) else "NON-FACE"
        true = "FACE" if lbl == 1 else "NON-FACE"
        print(f"  true={true:8s}  pred={pred}")


def demo_opencv_balaclava(image_path: str):
    """
    Run the hybrid balaclava detector on a real image file.
    Usage: python viola_jones_balaclava.py <path_to_image>
    """
    print("=" * 60)
    print("Balaclava Detector (OpenCV Haar cascade)")
    print("=" * 60)

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: could not read '{image_path}'")
        return

    detector = BalaclavadDetector()
    detections = detector.detect(image)

    print(f"Found {len(detections)} detection(s):")
    for d in detections:
        print(f"  type={d['type']}  bbox=({d['x']},{d['y']},{d['w']},{d['h']})")

    out = detector.draw_detections(image, detections)
    out_path = image_path.rsplit('.', 1)[0] + '_detected.jpg'
    cv2.imwrite(out_path, out)
    print(f"Saved annotated image to: {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys

    # Always run the from-scratch demo to show the algorithm
    demo_from_scratch_vj()

    # If an image path is provided, also run the practical detector
    if len(sys.argv) > 1:
        demo_opencv_balaclava(sys.argv[1])
    else:
        print("\nTip: pass an image path as an argument to run the "
              "practical balaclava detector:\n"
              "  python viola_jones_balaclava.py path/to/balaclava_image.jpg")