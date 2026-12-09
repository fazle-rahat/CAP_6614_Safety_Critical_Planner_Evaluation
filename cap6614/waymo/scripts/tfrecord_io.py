"""Minimal TFRecord reader (no TensorFlow): yields raw record bytes."""
import struct


def read_records(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (length,) = struct.unpack("<Q", head[:8])
            data = f.read(length)
            f.read(4)  # data crc
            yield data
