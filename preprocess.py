import os
import torch
import cv2
import random
import argparse

import pandas as pd
import numpy as np
from skimage import io, filters, color, morphology
from scipy import ndimage
from PIL import Image
from utils import normalize_percentile_to_255

def img_remove_artifact(img, min_size, area_threshold):
    threshold_binary = img > filters.threshold_multiotsu(img, classes=2)
    threshold_binary = morphology.binary_erosion(threshold_binary)
    keep_mask = morphology.remove_small_objects(threshold_binary, min_size=min_size)
    keep_mask = morphology.remove_small_holes(keep_mask, area_threshold=area_threshold)
    
    img_filter = np.multiply(img, keep_mask)
    
    return img_filter, keep_mask

def canny_edge_detector(image, low_threshold=30, high_threshold=50, kernel_size=3,
                         edge_dilation=3, multi_scale=False):
    # Apply Gaussian blur to reduce noise and improve edge detection
    # Use kernel_size=1 to skip blur (no blur)
    if kernel_size > 1:
        blurred_image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    else:
        blurred_image = image

    # Multi-scale edge detection for richer, more detailed contours
    if multi_scale:
        # Detect edges at multiple scales and combine them
        scales = [3, 5, 7]
        edges_list = []
        for scale in scales:
            if scale > 1:
                scaled_img = cv2.GaussianBlur(image, (scale, scale), 0)
            else:
                scaled_img = image
            edges = cv2.Canny(scaled_img, low_threshold, high_threshold)
            edges_list.append(edges)
        # Combine by taking maximum (union of all edges)
        magnitude = np.maximum.reduce(edges_list)
    else:
        # Standard single-scale Canny edge detection
        magnitude = cv2.Canny(blurred_image, low_threshold, high_threshold)

    # Optional: Dilate (thicken) edges to make them more visible and connected
    if edge_dilation > 0:
        kernel = np.ones((edge_dilation, edge_dilation), np.uint8)
        magnitude = cv2.dilate(magnitude, kernel, iterations=1)

    magnitude = normalize_percentile_to_255(magnitude)

    return magnitude

def main(args):
    image_folder = os.path.join(args.data_directory, args.domain_img_folder)
    contour_folder = os.path.join(args.data_directory, args.domain_contour_folder)
    os.makedirs(contour_folder, exist_ok=True)

    img_name_list = []
    contour_name_list = []
    original_path_list = []

    # Recursively walk through all subdirectories
    for root, dirs, files in os.walk(image_folder):
        for f in files:
            # Skip non-image files
            if not f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                continue

            img_path = os.path.join(root, f)

            # Get relative path from image_folder and extract patient/folder info
            rel_path = os.path.relpath(root, image_folder)

            # Create flattened filename with patient info
            if rel_path == '.':
                # Images are directly in the image_folder
                output_filename = f
            else:
                # Replace path separators with underscores to flatten
                # e.g., patient_A/slices/slice_001.png -> patient_A_slices_slice_001.png
                patient_prefix = rel_path.replace(os.sep, '_')
                output_filename = f"{patient_prefix}_{f}"

            img = Image.open(img_path).convert("L")
            np_img = np.array(img)

            if args.remove_artifact:
                np_img, keep_mask = img_remove_artifact(np_img, args.min_size, args.area_threshold)

            np_contour = canny_edge_detector(np_img, args.low_threshold, args.high_threshold, args.kernel_size,
                                            args.edge_dilation, args.multi_scale)

            contour = Image.fromarray(np_contour)

            contour.save(os.path.join(contour_folder, output_filename))

            original_path_list.append(os.path.relpath(img_path, args.data_directory))
            img_name_list.append(output_filename)
            contour_name_list.append(output_filename)

    df_meta = pd.DataFrame({
        "original_path": original_path_list,
        "image_name": img_name_list,
        "contour_name": contour_name_list
    })

    df_meta.to_csv(os.path.join(args.data_directory, args.domain_meta_path))    

if __name__ == "__main__":
    # Parse args:
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_directory', type=str, required=True)
    parser.add_argument('--domain_img_folder', type=str, required=True, help="name of the folder containing images from the domain")
    parser.add_argument('--domain_contour_folder', type=str, required=True, help="name of the folder containing contours from the domain")
    parser.add_argument('--domain_meta_path', type=str, required=True, help="path of the domain meta under data_directory")

    ## Remove non-significant artifacts
    parser.add_argument('--remove_artifact', action='store_true')
    parser.add_argument('--min_size', type=int, default=8000)
    parser.add_argument('--area_threshold', type=int, default=3000)

    ## Canny edge
    parser.add_argument('--low_threshold', type=int, default=80)
    parser.add_argument('--high_threshold', type=int, default=150)
    parser.add_argument('--kernel_size', type=int, default=3)

    ## Edge enhancement options
    parser.add_argument('--edge_dilation', type=int, default=3, help='Kernel size for edge dilation (thickening). 0 = no dilation, 3-4 recommended for thicker edges')
    parser.add_argument('--multi_scale', action='store_true', help='Enable multi-scale edge detection for richer contours')

    args = parser.parse_args()

    main(args)
    