"""Label rule shared by the scripts that do not need PyTorch.

Labels are RGB JPEGs with injury painted in red. JPEG compression leaves faint red values in the 8 x 8 blocks around
each mark, so the revised paper counts a pixel as injury only when its red value is at least 128. A threshold of 0
reproduces the first draft (red > 0), which enlarges the labeled area by about 25%.
"""
LABEL_THRESHOLD = 128


def binarize_label(red, threshold=LABEL_THRESHOLD):
    """red: uint8 array of the label's red channel. Returns a boolean injury mask."""
    return red > 0 if threshold == 0 else red >= threshold
