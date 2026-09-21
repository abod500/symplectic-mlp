import torch.nn.functional as F
from torch import Tensor


def mse_loss(
        prediction: Tensor,
        target: Tensor,
) -> Tensor:
    return F.mse_loss(prediction, target)