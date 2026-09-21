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

    fig.tight_layout()

    return fig, ax

def plot_rollout_time_series(
        reference: Tensor,
        predictions: dict[str, Tensor],
        dt: float, 
        q_dim: int
):
    reference = reference.detach().cpu()

    if q_dim < 2:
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

    else:
        fig, ax = plt.subplots()
        ax.plot(reference[:,0], reference[:,1], label='VV')
        for name, prediction in predictions.items():
            prediction = prediction.detach().cpu()
            ax.plot(prediction[:,0], prediction[:,1], label=name)

        ax.set_xlabel('q1')
        ax.set_ylabel('q2')
        # ax.set_aspect('equal')
        ax.legend()

        ax.set_xlim(-0.5, 1)
        ax.set_ylim(-0.5, 1)

        fig.tight_layout()

    return fig, ax

def plot_configuration_space(trajectory: Tensor):
    trajectory = trajectory.detach().cpu()

    q = trajectory[:, :2]

    fig, ax = plt.subplots()
    ax.plot(q[:,0], q[:,1], label='trajectory')
    ax.scatter(q[0,0], q[0,1], color='green', label='start')

    ax.set_xlabel('q1')
    ax.set_ylabel('q2')
    ax.set_aspect('equal')
    ax.legend()

    fig.tight_layout()

    return fig, ax

def plot_energy_time_series(
        trajectory: Tensor,
        dt: float,
        mass: float,
        potential_energy_fn: callable,
):
    trajectory = trajectory.detach().cpu()
    n_steps = len(trajectory)
    time = torch.arange(n_steps) * dt

    potential_energy = potential_energy_fn(trajectory)
    kinetic_energy = 0.5 * trajectory[:, 1] ** 2 / mass

    total_energy = potential_energy + kinetic_energy

    plt.figure()
    plt.plot(time, total_energy, label="total energy(t)")
    # plt.ylim([-1,100])

    plt.xlabel('time')
    plt.ylabel('energy')
    plt.legend()
    plt.tight_layout()
    plt.show()