"""Convert a photo into a cartoon-style image with OpenCV."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def resize_image(image, max_dimension):
    """Resize large images while preserving aspect ratio."""
    if max_dimension <= 0:
        return image

    height, width = image.shape[:2]
    largest_side = max(height, width)

    if largest_side <= max_dimension:
        return image

    scale = max_dimension / largest_side
    new_size = (int(width * scale), int(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def quantize_colors(image, levels):
    """Reduce the number of color values for a posterized look."""
    step = 256.0 / levels
    quantized = (np.floor(image.astype(np.float32) / step) * step) + step / 2
    return np.clip(quantized, 0, 255).astype(np.uint8)


def cartoonify(
    image,
    color_levels=8,
    bilateral_iterations=3,
    edge_block_size=9,
    edge_constant=2,
):
    """Apply smoothing, color quantization, and a black edge mask."""
    if image is None:
        raise ValueError("Could not read the input image.")

    if color_levels < 2 or color_levels > 32:
        raise ValueError("color_levels must be between 2 and 32.")

    if bilateral_iterations < 1:
        raise ValueError("bilateral_iterations must be at least 1.")

    if edge_block_size < 3 or edge_block_size % 2 == 0:
        raise ValueError("edge_block_size must be an odd number of 3 or more.")

    smoothed = image.copy()
    for _ in range(bilateral_iterations):
        smoothed = cv2.bilateralFilter(
            smoothed,
            d=9,
            sigmaColor=75,
            sigmaSpace=75,
        )

    color_image = quantize_colors(smoothed, color_levels)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)

    edge_mask = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_MEAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=edge_block_size,
        C=edge_constant,
    )

    cartoon = cv2.bitwise_and(color_image, color_image, mask=edge_mask)
    return cartoon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--max-dimension",
        type=int,
        default=1600,
        help="Resize so the largest side is at most this size; use 0 to keep original size.",
    )
    parser.add_argument(
        "--colors",
        type=int,
        default=8,
        help="Number of levels per color channel (2–32).",
    )
    parser.add_argument("--bilateral-iterations", type=int, default=3)
    parser.add_argument("--edge-block-size", type=int, default=9)
    parser.add_argument("--edge-constant", type=int, default=2)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input image not found: {args.input}")

    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(
            f"OpenCV could not read {args.input}. Try a JPG or PNG image."
        )

    image = resize_image(image, args.max_dimension)
    result = cartoonify(
        image,
        color_levels=args.colors,
        bilateral_iterations=args.bilateral_iterations,
        edge_block_size=args.edge_block_size,
        edge_constant=args.edge_constant,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result):
        raise OSError(f"Could not save output image to {args.output}")

    print(f"Saved cartoon image: {args.output.resolve()}")
    print(f"Output dimensions: {result.shape[1]} × {result.shape[0]}")


if __name__ == "__main__":
    main()