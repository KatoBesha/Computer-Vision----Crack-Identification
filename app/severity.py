import numpy as np


def measure_mask(mask):
    """Return simple pixel-based mask measurements.

    This is a rough image-space estimate. It is not a physical measurement
    and is not an engineering safety rating.
    """
    if mask is None:
        return None

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    points = np.argwhere(binary > 0)

    if len(points) == 0:
        return {
            "crack_pixels": 0,
            "length_pixels": 0.0,
            "average_width_pixels": 0.0,
            "severity_band": "No segmented crack",
        }

    y_min, x_min = points.min(axis=0)
    y_max, x_max = points.max(axis=0)

    height = int(y_max - y_min + 1)
    width = int(x_max - x_min + 1)
    length = float(max(height, width))
    area = int(binary.sum())
    average_width = float(area / length) if length > 0 else 0.0

    # These are provisional image-space bands only. They must be reviewed
    # against the team's data and must not be called structural severity.
    if length < 50:
        band = "Short (pixel-based)"
    elif length < 150:
        band = "Medium (pixel-based)"
    else:
        band = "Long (pixel-based)"

    return {
        "crack_pixels": area,
        "length_pixels": length,
        "average_width_pixels": average_width,
        "severity_band": band,
    }
