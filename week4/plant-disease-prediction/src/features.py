"""Extract handcrafted color, texture, and contour features from leaf images."""

from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def extract_features(image_path, image_size=128):
    """Return a numeric feature vector for one image."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    image = cv2.resize(image, (image_size, image_size))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Color histogram: 8 bins per HSV channel.
    color_features = []
    channel_ranges = [(0, 180), (0, 256), (0, 256)]

    for channel, value_range in enumerate(channel_ranges):
        histogram = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [8],
            list(value_range),
        )
        cv2.normalize(histogram, histogram)
        color_features.extend(histogram.flatten())

    # GLCM texture features on a 32-level grayscale image.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_32 = (gray // 8).astype(np.uint8)

    glcm = graycomatrix(
        gray_32,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )

    texture_features = []
    for property_name in [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM",
    ]:
        texture_features.extend(
            graycoprops(glcm, property_name).flatten()
        )

    # Simple contour shape features from an Otsu-thresholded saturation mask.
    saturation = hsv[:, :, 1]
    _, mask = cv2.threshold(
        saturation,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    image_area = float(image_size * image_size)
    contour_count = len(contours)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perimeter = float(cv2.arcLength(largest, True))
        x, y, width, height = cv2.boundingRect(largest)
        rectangle_area = float(max(width * height, 1))
        hull_area = float(cv2.contourArea(cv2.convexHull(largest)))

        contour_features = [
            area / image_area,
            perimeter / (4 * image_size),
            width / max(height, 1),
            area / rectangle_area,
            area / max(hull_area, 1.0),
            float(contour_count),
        ]
    else:
        contour_features = [0.0] * 6

    return np.asarray(
        color_features + texture_features + contour_features,
        dtype=np.float32,
    )


def collect_images(dataset_dir, crops, max_per_class, random_seed=42):
    """Find class-folder images, optionally limiting examples per class."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {dataset_dir}")

    image_extensions = {".jpg", ".jpeg", ".png"}
    image_paths = []
    labels = []
    rng = np.random.default_rng(random_seed)

    class_folders = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    selected_folders = [
        folder
        for folder in class_folders
        if any(crop.lower() in folder.name.lower() for crop in crops)
    ]

    if not selected_folders:
        raise ValueError(
            f"No class folders matched crops {crops} inside {dataset_dir}."
        )

    for folder in selected_folders:
        files = sorted(
            path
            for path in folder.rglob("*")
            if path.suffix.lower() in image_extensions
        )
        if max_per_class and len(files) > max_per_class:
            indices = rng.choice(len(files), size=max_per_class, replace=False)
            files = [files[index] for index in sorted(indices)]

        image_paths.extend(files)
        labels.extend([folder.name] * len(files))

    if not image_paths:
        raise ValueError(f"No image files found inside {dataset_dir}.")

    return image_paths, labels