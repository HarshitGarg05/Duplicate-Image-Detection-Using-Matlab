# 🔍 SIFT-based Duplicate Image Detector (MATLAB)

A high-performance MATLAB implementation for detecting and managing duplicate images using Scale-Invariant Feature Transform (SIFT) and RANSAC verification.

## 🌟 Overview

This project provides a robust solution for identifying duplicate or near-duplicate images within a directory. Unlike simple hash-based methods, this tool uses computer vision techniques to detect duplicates even if they have been resized, slightly rotated, or have minor compression artifacts.

## ✨ Key Features

- **Intelligence SIFT Matching:** Uses descriptors to find similar visual patterns across images.
- **RANSAC Verification:** Employs Random Sample Consensus to verify geometric consistency, drastically reducing false positives.
- **Performance Optimized:** Includes automatic image resizing (512x512) and keypoint capping to ensure fast processing of large datasets.
- **Visual Feedback:** Generates a "montage" figure showing matched features between detected duplicates.
- **Automated Management:** Identifies groups of duplicates and offers automated deletion of redundant files while keeping one original.

## 🚀 How to Use

1. **Setup:** Place your images in a directory (default is `Test/`).
2. **Configure:** Open `detect_duplicates.m` and set the `folder` variable to your target directory.
3. **Execute:** Run the script in MATLAB.
4. **Review:** 
   - The script will output image pairs being compared.
   - It will display a summary of duplicates found.
   - By default, it will delete duplicate images (Set `TEST = true` to perform a dry run without deletion).

## 🛠️ Configuration Parameters

You can fine-tune the detection sensitivity in the script:
- `RATIO_THRESH`: Threshold for SIFT descriptor matching (default: 0.85).
- `SIFT_MATCH_MIN`: Minimum number of inliers required to classify as a duplicate.
- `RANSAC_THRESH`: Tolerance for geometric transform estimation.

## 📄 Output

The script provides a detailed summary in the console:
- Total images scanned.
- Number of duplicate groups found.
- Count of images to keep vs. delete.
- Final count of unique images remaining.

---
*Developed for MATLAB with Computer Vision Toolbox.*
