import matplotlib.pyplot as plt
import torch
from torch import Tensor


def plot_coordinate_time_series(
        trajecotry: Tensor,
        dt: float,
        stride: int | None = None,
):
    traj = trajecotry.detach().cpu()
    n_steps = len(traj)
    time = torch.arange(n_steps) * dt

    q = traj[:, 0]
    p = traj[:, 1]

    plt.figure()
    plt.plot(time, q, label="q(t)")
    plt.plot(time, p, label="p(t)")

    if stride is not None:
        plt.scatter(time[::stride],q[::stride],label=f"q stride = {stride}")

    plt.xlabel('time')
    plt.ylabel('state')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_symplectic_error(
        errors: dict[str, Tensor],
        dt: float,
):
    fig,ax = plt.subplots()

    for name, error in errors.items():
        error = error.detach().cpu()
        time = torch.arange(len(error)) * dt

        ax.plot(time, error, label=name)

    

    ax.set_xlabel('time')
    ax.set_ylabel('symplectic error')
    ax.legend()
    ax.set_ylim(-0.0001,0.0001)

    fig.tight_layout()

    return fig, ax

def plot_rollout_time_series(
        reference: Tensor,
        predictions: dict[str, Tensor],
        dt: float
):
    reference = reference.detach().cpu()

    time = torch.arange(len(reference)) * dt

    fig, ax = plt.subplots()
    ax.plot(time, reference[:,0], label='q VV')
    for name, prediction in predictions.items():
        prediction = prediction.detach().cpu()
        ax.plot(time, prediction[:,0], label=name)

    ax.set_xlabel('time')
    ax.set_ylabel('state')
    ax.legend()
    ax.set_ylim(-2, 2)

    fig.tight_layout()

    return fig, ax