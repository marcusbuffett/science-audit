import cv2 as cv
import numpy as np


def channel_range(image):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        return image.min(axis=2), image.max(axis=2)
    b, g, r = cv.split(image)
    return cv.min(cv.min(b, g), r), cv.max(cv.max(b, g), r)


def channel_spread(image):
    lo, hi = channel_range(image)
    return hi - lo
