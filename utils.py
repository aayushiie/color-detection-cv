import cv2 as cv
import numpy as np

def create_mask(hsv, color_range):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in color_range:
        mask +=cv.inRange(hsv, lower, upper)
    return mask

def clean_mask(mask):
    kernel = np.ones((5,5), np.uint8)
    mask = cv.dilate(mask, kernel, iterations=1)
    return mask