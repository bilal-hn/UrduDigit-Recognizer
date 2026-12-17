"""
hoda.py - reader for the HODA Persian handwritten digit database (.cdb files).

HODA: 102,352 handwritten Persian digits from about 12,000 registration forms
(Khosravi & Kabir, Pattern Recognition Letters, 2007). Files from
https://github.com/amir-saniyan/HodaDatasetReader (folder DigitDB).

Persian and Urdu digits are the same Unicode characters (U+06F0..U+06F9).
0 1 2 3 5 8 9 are written the same way; 4, 6 and 7 usually have a different
shape in Urdu (and 5 is often a heart in Urdu, a circle in Persian).
We use HODA for EXTRA training data: it teaches the CNN many more writers,
and the Persian forms of 4/6 that many people in Pakistan also use.

.cdb format: a 1024-byte header, then for every sample:
  0xFF, label, [width, height], byte count, run-length encoded binary image
  (each row = alternating counts of white and black pixels).
"""
import struct

import numpy as np


def read_cdb(path):
    data = open(path, "rb").read()
    width, height = data[4], data[5]          # 0 = every image has its own size
    total = struct.unpack_from("<I", data, 6)[0]
    image_type = data[522]                    # 0 = binary (run-length encoded)
    fixed_size = width > 0 and height > 0
    pos = 1024
    images, labels = [], []
    for _ in range(total):
        pos += 1                              # start byte (0xFF)
        label = data[pos]
        pos += 1
        if not fixed_size:
            width, height = data[pos], data[pos + 1]
            pos += 2
        pos += 2                              # byte count (not needed)
        img = np.zeros((height, width), dtype=np.uint8)
        if image_type == 0:
            for y in range(height):
                x, ink = 0, False             # every row starts with background
                while x < width:
                    run = data[pos]
                    pos += 1
                    if ink:
                        img[y, x:x + run] = 255
                    ink = not ink
                    x += run
        else:                                 # grayscale: plain bytes
            img = np.frombuffer(data, np.uint8, width * height, pos).reshape(height, width)
            pos += width * height
        images.append(img)
        labels.append(label)
    return images, np.array(labels)
