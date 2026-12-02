import argparse
from pathlib import Path

import cv2
import numpy as np

PATTERNS_DIR = Path(__file__).parent / "patterns"
IMAGES_DIR = Path(__file__).parent / "images"
FEATURES_FILE = PATTERNS_DIR / "sift_features.npz"
OVERLAY_MAX_SIZE = 160
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def extract_patterns(sift):
    patterns = []
    for path in sorted(PATTERNS_DIR.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Skipping unreadable image: {path.name}")
            continue
        keypoints, descriptors = sift.detectAndCompute(image, None)
        if descriptors is None or len(keypoints) < 8:
            print(f"Skipping image with too few SIFT features: {path.name}")
            continue
        points = np.array(
            [
                (kp.pt[0], kp.pt[1], kp.size, kp.angle, kp.response, kp.octave, kp.class_id)
                for kp in keypoints
            ],
            dtype=np.float64,
        )
        patterns.append(
            {
                "name": path.name,
                "size": (image.shape[1], image.shape[0]),
                "keypoints": keypoints,
                "keypoint_data": points,
                "descriptors": descriptors,
            }
        )

    if not patterns:
        raise RuntimeError(f"No usable pattern images found in {PATTERNS_DIR}")

    saved = {"names": np.array([p["name"] for p in patterns])}
    for index, pattern in enumerate(patterns):
        saved[f"keypoints_{index}"] = pattern["keypoint_data"]
        saved[f"descriptors_{index}"] = pattern["descriptors"]
    np.savez_compressed(FEATURES_FILE, **saved)
    print(f"Saved SIFT features for {len(patterns)} patterns to {FEATURES_FILE}")
    return patterns


def load_overlays(patterns):
    overlays = {}
    for path in sorted(IMAGES_DIR.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is not None:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            image_height, image_width = image.shape[:2]
            scale = min(1.0, OVERLAY_MAX_SIZE / max(image_height, image_width))
            if scale < 1:
                image = cv2.resize(
                    image,
                    (max(1, round(image_width * scale)), max(1, round(image_height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            overlays[path.name] = image
    for pattern in patterns:
        if pattern["name"] not in overlays:
            print(f"No matching overlay image for: {pattern['name']}")
    return overlays


def draw_overlay(frame, image, center):
    image_height, image_width = image.shape[:2]
    x, y = center
    left, top = x - image_width // 2, y - image_height // 2
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(frame.shape[1], left + image_width), min(frame.shape[0], top + image_height)
    if x1 >= x2 or y1 >= y2:
        return
    overlay = image[y1 - top:y2 - top, x1 - left:x2 - left]
    region = frame[y1:y2, x1:x2]
    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3:4] / 255.0
        region[:] = (overlay[:, :, :3] * alpha + region * (1 - alpha)).astype(np.uint8)
    else:
        region[:] = overlay


def draw_matches(frame, frame_keypoints, frame_descriptors, patterns, overlays, matcher):
    if frame_descriptors is None:
        return
    height, width = frame.shape[:2]
    best_inliers = 0
    best_overlay = None
    best_center = None
    for pattern in patterns:
        overlay = overlays.get(pattern["name"])
        if overlay is None:
            continue
        pairs = matcher.knnMatch(pattern["descriptors"], frame_descriptors, k=2)
        good = [
            first
            for pair in pairs
            if len(pair) == 2
            for first, second in [pair]
            if first.distance < 0.72 * second.distance
        ]
        if len(good) < 8:
            continue

        source = np.asarray([pattern["keypoints"][m.queryIdx].pt for m in good], dtype=np.float32)
        target = np.asarray([frame_keypoints[m.trainIdx].pt for m in good], dtype=np.float32)
        homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, 5.0)
        inlier_count = 0 if inliers is None else np.count_nonzero(inliers)
        if homography is None or inlier_count < 6:
            continue

        center = np.asarray([[[pattern["size"][0] / 2, pattern["size"][1] / 2]]], dtype=np.float32)
        center = cv2.perspectiveTransform(center, homography)[0, 0]
        if not np.isfinite(center).all():
            continue
        x, y = np.rint(center).astype(int)
        if not (0 <= x < width and 0 <= y < height):
            continue
        if inlier_count > best_inliers:
            best_inliers = inlier_count
            best_overlay = overlay
            best_center = (x, y)

    if best_overlay is not None:
        draw_overlay(frame, best_overlay, best_center)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-only", action="store_true", help="save pattern features and exit")
    args = parser.parse_args()

    sift_create = getattr(cv2, "SIFT_create", None)
    if sift_create is None:
        raise RuntimeError("This OpenCV build has no SIFT; install a current opencv-python package")
    sift = sift_create()
    patterns = extract_patterns(sift)
    if args.extract_only:
        return
    overlays = load_overlays(patterns)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam (camera index 0)")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read webcam frame")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_keypoints, frame_descriptors = sift.detectAndCompute(gray, None)
            draw_matches(frame, frame_keypoints, frame_descriptors, patterns, overlays, matcher)
            cv2.imshow("SIFT pattern matcher (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


main()
