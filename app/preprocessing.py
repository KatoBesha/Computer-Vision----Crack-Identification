import numpy as np
from PIL import Image


def prepare_image(image):
    """Convert a Gradio/Pillow image into an RGB NumPy array."""
    if image is None:
        raise ValueError("Please upload an image first.")

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    image = image.convert("RGB")
    return np.asarray(image)


def ensure_rgb(image_array):
    """Make sure an image array has three RGB channels."""
    array = np.asarray(image_array)

    if array.ndim == 2:
        array = np.stack((array, array, array), axis=-1)

    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("The uploaded image must have three colour channels.")

    return array.astype(np.uint8)
