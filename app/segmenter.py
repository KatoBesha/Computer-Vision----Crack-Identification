class CrackSegmenter:
    """U-Net integration point.

    This class intentionally does not load a guessed checkpoint. A PyTorch
    state_dict cannot be reconstructed reliably without the exact model class
    and preprocessing used during training.

    Once the modelling teammate provides those details, implement:
      - load_model()
      - predict_mask(rgb_image)

    predict_mask should return a 2D NumPy binary mask with values 0 and 1,
    having the same height and width as the original image.
    """

    def __init__(self):
        self.model = None
        self.status = (
            "U-Net is not connected yet. Waiting for the model definition, "
            "checkpoint and preprocessing details."
        )

    def is_ready(self):
        return self.model is not None

    def predict_mask(self, rgb_image):
        if not self.is_ready():
            return None

        raise NotImplementedError(
            "Connect this method to the team's actual U-Net implementation."
        )
