"""
Post-processing functions for detected contours.
Standalone, reusable by any detection method or as a separate API step.
All operations are deterministic with explicit parameters.
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2


def compute_shape_descriptors(contour: np.ndarray) -> dict:
    """Compute shape descriptors for a single contour.

    Returns:
        Dict with keys: circularity (0-1), solidity (0-1), extent (0-1), perimeter, convex_hull_area
    """
    area = cv2.contourArea(contour)
    if area <= 0:
        return {
            "circularity": 0.0,
            "solidity": 0.0,
            "extent": 0.0,
            "perimeter": 0.0,
            "convex_hull_area": 0.0,
        }

    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return {
            "circularity": 0.0,
            "solidity": 0.0,
            "extent": 0.0,
            "perimeter": 0.0,
            "convex_hull_area": 0.0,
        }

    # Circularity: 4*pi*area / perimeter^2 (1 = perfect circle)
    circularity = (4 * np.pi * area) / (perimeter ** 2)

    # Solidity: area / convexHullArea (1 = no holes/indentations)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0

    # Extent: area / boundingRectArea (1 = fills bounding box completely)
    x, y, w, h = cv2.boundingRect(contour)
    rect_area = w * h
    extent = area / rect_area if rect_area > 0 else 0.0

    return {
        "circularity": float(circularity),
        "solidity": float(solidity),
        "extent": float(extent),
        "perimeter": float(perimeter),
        "convex_hull_area": float(hull_area),
    }


def filter_by_shape(
    contours: List[np.ndarray],
    min_circularity: Optional[float] = None,
    min_solidity: Optional[float] = None,
    min_extent: Optional[float] = None,
) -> Tuple[List[np.ndarray], List[dict]]:
    """Filter contours by shape descriptors.

    Args:
        contours: List of OpenCV contour arrays.
        min_circularity: Minimum circularity (0-1). None to skip.
        min_solidity: Minimum solidity (0-1). None to skip.
        min_extent: Minimum extent (0-1). None to skip.

    Returns:
        Tuple of (filtered_contours, shape_scores_for_all).
        shape_scores_for_all contains descriptors for every input contour (including rejected ones),
        so the caller can report why each was filtered.
    """
    if not contours:
        return [], []

    all_scores = [compute_shape_descriptors(c) for c in contours]
    filtered = []

    for contour, scores in zip(contours, all_scores):
        keep = True
        if min_circularity is not None and scores["circularity"] < min_circularity:
            keep = False
        if min_solidity is not None and scores["solidity"] < min_solidity:
            keep = False
        if min_extent is not None and scores["extent"] < min_extent:
            keep = False

        if keep:
            filtered.append(contour)

    return filtered, all_scores


def hull_cleanup(
    contour: np.ndarray,
    tolerance_px: int = 5,
) -> np.ndarray:
    """Clean up edge debris from a contour using convex hull erosion.

    Strategy: compute the convex hull of the contour, erode it by tolerance_px,
    then keep only the portion of the original contour that lies inside the
    eroded hull. This removes small protrusions (crumbs) at the edges while
    preserving the main shape.

    Args:
        contour: OpenCV contour array.
        tolerance_px: Erosion distance in pixels. Larger = more aggressive cleanup.

    Returns:
        Cleaned contour. May be empty if erosion removes everything.
    """
    if len(contour) == 0:
        return contour

    hull = cv2.convexHull(contour)

    # Create a mask from the convex hull
    mask = np.zeros((1, 1), dtype=np.uint8)
    # We need actual image dimensions — use bounding box of original contour
    x, y, w, h = cv2.boundingRect(hull)
    if w == 0 or h == 0:
        return contour

    mask = np.zeros((h + tolerance_px * 2, w + tolerance_px * 2), dtype=np.uint8)
    hull_shifted = hull.copy()
    hull_shifted[:, :, 0] += tolerance_px - x
    hull_shifted[:, :, 1] += tolerance_px - y

    cv2.fillConvexPoly(mask, hull_shifted, 255)

    # Erode the hull mask by tolerance_px
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(mask, kernel, iterations=tolerance_px)

    # Create a mask from the original contour
    obj_mask = np.zeros_like(eroded)
    contour_shifted = contour.copy()
    contour_shifted[:, :, 0] += tolerance_px - x
    contour_shifted[:, :, 1] += tolerance_px - y
    cv2.fillPoly(obj_mask, [contour_shifted], 255)

    # Intersection: keep only pixels that are in both original contour AND eroded hull
    cleaned_mask = cv2.bitwise_and(obj_mask, eroded)

    if cv2.countNonZero(cleaned_mask) == 0:
        return contour

    # Extract contour from cleaned mask
    cleaned_contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not cleaned_contours:
        return contour

    # Return the largest contour from the cleaned result
    best = max(cleaned_contours, key=cv2.contourArea)

    # Shift back to original coordinates
    best[:, :, 0] -= tolerance_px - x
    best[:, :, 1] -= tolerance_px - y

    return best


def multi_scale_morphology(
    mask: np.ndarray,
    kernel_sizes: Optional[List[int]] = None,
) -> np.ndarray:
    """Apply cascaded morphological open/close with increasing kernel sizes.

    Stops when no more small components are removed (convergence-based).

    Args:
        mask: Binary input mask (uint8, 0/255).
        kernel_sizes: List of odd kernel sizes to try in order. Default [3, 5, 7].

    Returns:
        Cleaned binary mask.
    """
    if kernel_sizes is None:
        kernel_sizes = [3, 5, 7]

    result = mask.copy()

    for ksize in kernel_sizes:
        if ksize % 2 == 0:
            ksize += 1

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        opened = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

        # Check convergence: if fewer than 0.1% of pixels changed, stop
        diff = cv2.absdiff(result, closed)
        changed_ratio = np.count_nonzero(diff > 0) / max(1, result.size)

        result = closed

        if changed_ratio < 0.001:
            break

    return result


def separate_touching_objects(
    mask: np.ndarray,
    min_object_area: float = 100.0,
) -> List[np.ndarray]:
    """Separate touching objects using distance transform + watershed on a binary mask.

    Args:
        mask: Binary input mask (uint8, 0/255).
        min_object_area: Minimum area for a valid object segment.

    Returns:
        List of individual object masks (one per separated component).
    """
    if cv2.countNonZero(mask) == 0:
        return []

    # Distance transform
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    # Find peaks as markers
    max_dist = float(np.max(dist))
    if max_dist <= 0:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [mask]

    _, sure_fg = cv2.threshold(dist, max(2, max_dist * 0.3), 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)

    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = (markers + 1).astype(np.int32)

    # Background for watershed
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sure_bg = cv2.dilate(mask, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg.astype(np.uint8))
    _, unknown_mask = cv2.threshold(unknown, 0, 255, cv2.THRESH_BINARY)
    markers[unknown_mask > 0] = 0

    if num_markers <= 1:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [mask]

    # Watershed
    dummy_img = np.zeros_like(mask, dtype=np.uint8)
    dummy_img[mask > 0] = 128
    cv2.watershed(dummy_img, markers)

    # Extract individual segments
    object_masks: List[np.ndarray] = []
    unique_labels = np.unique(markers)

    for label_val in unique_labels:
        if label_val <= 1:
            continue

        seg_mask = (markers == label_val).astype(np.uint8) * 255
        area = cv2.countNonZero(seg_mask)
        if area >= min_object_area:
            object_masks.append(seg_mask)

    return object_masks
