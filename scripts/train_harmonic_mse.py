import lightning as L
import torch
import matplotlib.pyplot as plt

from symplectic_mlp.data.datamodule import TrajectoryDataModule
from symplectic_mlp.data.trajectory import TrajectoryGenerator
from symplectic_mlp.integrators.velocity_verlet import VelocityVerlet
from symplectic_mlp.models.mlp import MLP
from symplectic_mlp.modules.dynamics_module import DynamicsModule
from symplectic_mlp.systems.harmonic_oscillator import HarmonicOscillator
from symplectic_mlp.visualization.plots import plot_rollout_time_series


L.seed_everything(42)
print("CUDA availabel: ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU: ", torch.cuda.get_device_name(0))

dt=0.001
n_steps=10000
stride=1
batch_size=8
z0=torch.tensor([1.0, 0.0], dtype=torch.float32)

system = HarmonicOscillator(mass=1.0, spring_constant=1.0)
integrator = VelocityVerlet(system, dt=dt)


data = TrajectoryDataModule(
    system=system,
    integrator=integrator,
    z0=z0,
    dt=dt,
    n_steps=n_steps,
    stride=stride,
    batch_size=batch_size,
    train_fraction=0.8
)

model = MLP(
    input_dim=system.state_dim,
    output_dim=system.state_dim,
    hidden_dim=128,
    n_hidden_layers=2
)

module = DynamicsModule(
    model,
    q_dim=system.q_dim,
    learning_rate=1e-3,
    symplectic_weight=1.0,
    step_size=1000,
    gamma=0.7
)

trainer = L.Trainer(
    accelerator='gpu',
    devices=1,
    max_epochs=20,
    log_every_n_steps=1,
    enable_checkpointing=False
)

trainer.fit(module, datamodule=data)

val_loader = data.val_dataloader()
x, y = next(iter(val_loader))
x = x.to(module.device)
y = y.to(module.device)

module.eval()
with torch.no_grad():
    prediction = module(x)

print('Input: ', x[:3])
print('Target: ', y[:3])
print('Prediction: ', prediction[:3])
print("Validation batch MSE: ", torch.mean((prediction - y)**2).item())

model_dt = dt * stride
dense_ref = data.trajectory
ref_rollout = dense_ref[::stride]

rollout_z0 = ref_rollout[0].to(module.device)
model_integrator = module.model

model_rollout_generator = TrajectoryGenerator(
    integrator=model_integrator,
    n_steps=len(ref_rollout)-1
)

model_integrator.eval()
with torch.no_grad():
    predicted_rollout = model_rollout_generator.generate(rollout_z0)

print('reference: ', ref_rollout.shape)
print('prediction: ', predicted_rollout.shape)

plot_rollout_time_series(
    reference=ref_rollout,
    prediction=predicted_rollout,
    dt=model_dt
)

plt.show()
