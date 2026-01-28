import torch
import torch.nn as nn

class BinaryClassifier(nn.Module):
    """
    Generic binary classifier.
    Used for image, audio, and video dummy models.
    """

    def __init__(self, input_dim=1):
        super().__init__()
        self.fc = nn.Linear(input_dim, 1)

    def forward(self, x):
        # We do not care about real features in dummy mode
        batch_size = x.shape[0]
        dummy_input = torch.zeros(batch_size, 1)
        return self.fc(dummy_input)
