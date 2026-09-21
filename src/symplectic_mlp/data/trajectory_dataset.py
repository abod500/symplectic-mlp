from torch import Tensor
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    def __init__(
            self,
            trajectory: Tensor,
            stride: int = 1,
    ):
        self.trajectory = trajectory
        self.stride = stride

    def __len__(self) -> int:
        return len(self.trajectory) - self.stride

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        x = self.trajectory[idx]
        y = self.trajectory[idx + self.stride]

        return x,y

    