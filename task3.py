import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import random


# Random seed for reproducability
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

# Functions to normalize and unnormalize
def normalize_z(z, mean, std):
    return (z - mean) / std


def unnormalize_z(z_norm, mean, std):
    return z_norm * std + mean

# PINN architecture
class LorentzPINN(nn.Module):

    def __init__(
        self,
        width=128,
        depth=4,
        init_m=1.2, # initialize q and m to the incorrect values to see if the network will successfully learn them
        init_q=0.8 ,
    ):

        super().__init__()

        self.log_m = nn.Parameter(
            torch.tensor(np.log(init_m), dtype=torch.float32)
        )

        self.log_q = nn.Parameter(
            torch.tensor(np.log(init_q), dtype=torch.float32)
        )

        layers = []
        layers.append(nn.Linear(1, width))
        layers.append(nn.Tanh())

        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(width, 4))
        self.net = nn.Sequential(*layers)

    def forward(self, tau):
        return self.net(tau)

    def get_m(self):
        return torch.exp(self.log_m)

    def get_q(self):
        return torch.exp(self.log_q)

    def get_alpha(self):
        return self.get_q() / self.get_m()


# Right side of the equations of motion
def lorentz_rhs_torch(z, m, q):

    vx = z[:, 0:1]
    vy = z[:, 1:2]
    x = z[:, 2:3]
    y = z[:, 3:4]

    eps = 1e-8

    r = torch.sqrt(x**2 + y**2 + eps)

    Ex = x / (100.0 * r**3)
    Ey = y / (100.0 * r**3)
    Bz = r

    alpha = q / m

    dvx_dt = alpha * (Ex + vy * Bz)
    dvy_dt = alpha * (Ey - vx * Bz)

    dx_dt = vx
    dy_dt = vy

    return torch.cat(
        [dvx_dt, dvy_dt, dx_dt, dy_dt],
        dim=1,
    )


def lorentz_rhs_numpy(z, m, q):

    vx, vy, x, y = z

    eps = 1e-12

    r = np.sqrt(x**2 + y**2 + eps)

    Ex = x / (100.0 * r**3)
    Ey = y / (100.0 * r**3)
    Bz = r

    alpha = q / m

    dvx_dt = alpha * (Ex + vy * Bz)
    dvy_dt = alpha * (Ey - vx * Bz)

    dx_dt = vx
    dy_dt = vy

    return np.array(
        [dvx_dt, dvy_dt, dx_dt, dy_dt],
        dtype=np.float32,
    )


def component_time_derivative(component, tau):

    return torch.autograd.grad(
        component,
        tau,
        grad_outputs=torch.ones_like(component),
        create_graph=True,
        retain_graph=True,
    )[0]


# Residuals
def physics_residual(model, tau_f, t_scale, z_mean, z_std,):
    z_norm = model(tau_f)

    z = unnormalize_z(z_norm, z_mean, z_std,)

    vx, vy = z[:, 0:1], z[:, 1:2]
    x, y = z[:, 2:3],z[:, 3:4]

    # Split the derivatives into x and y components
    dvx_dtau = component_time_derivative(vx, tau_f)
    dvy_dtau = component_time_derivative(vy, tau_f)

    dx_dtau = component_time_derivative(x, tau_f)
    dy_dtau = component_time_derivative(y, tau_f)

    dz_dt = torch.cat(
        [
            dvx_dtau / t_scale,
            dvy_dtau / t_scale,
            dx_dtau / t_scale,
            dy_dtau / t_scale,
        ],
        dim=1,
    )

    rhs = lorentz_rhs_torch(
        z,
        model.get_m(),
        model.get_q(),
    )

    return dz_dt - rhs, z


# Total loss function
def pinn_loss(
    model,
    tau_data,
    z_data_norm,
    tau_f,
    t_scale,
    z_mean,
    z_std,
    lambda_data=1.0,
    lambda_phys=1e-1,
    lambda_ic=10.0,
    lambda_param=1e-1,
):

    z_pred_norm = model(tau_data)

    data_loss = torch.mean((z_pred_norm - z_data_norm) ** 2)
    ic_loss = torch.mean((z_pred_norm[0:1] - z_data_norm[0:1]) ** 2)
    tau_f = (tau_f.clone().detach().requires_grad_(True))

    residual, _ = physics_residual(
        model,
        tau_f,
        t_scale,
        z_mean,
        z_std,
    )

    physics_loss = torch.mean(residual**2)
    param_reg = (model.log_m**2 + model.log_q**2)

    total_loss = (
        lambda_data * data_loss
        + lambda_phys * physics_loss
        + lambda_ic * ic_loss
       + lambda_param * param_reg
    )

    return (
        total_loss,
        data_loss,
        physics_loss,
        ic_loss,
        param_reg,
    )

# RK4 integrator
def rk4_integrate(z0, steps, h, m, q):

    traj = np.zeros((steps + 1, 4), dtype=np.float32)
    traj[0] = z0.astype(np.float32)
    z = z0.astype(np.float32).copy()

    for i in range(steps):
        k1 = lorentz_rhs_numpy(z, m, q)
        k2 = lorentz_rhs_numpy(z + 0.5 * h * k1, m, q)
        k3 = lorentz_rhs_numpy(z + 0.5 * h * k2, m, q)
        k4 = lorentz_rhs_numpy(z + h * k3, m, q)

        z = z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        traj[i + 1] = z
    return traj

# Plotting functions
def plot_test_rollout(test_states, pred):
    plt.figure()
    plt.plot(test_states[:, 2], test_states[:, 3], "b--", label="Test truth")
    plt.plot(pred[:, 2], pred[:, 3], "r", label="RK4 rollout")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.title("Configuration Space: PINN on $(v, x)$ Data")
    plt.legend()
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig("task3_test_rollout.pdf")

def main():
    set_seed(42)
    
    train_path = "train.txt"
    h = 0.1
    epochs = 50000

    base_lr = 3e-4
    warmup_epochs = 2000

    num_collocation_multiplier = 2
    print_every = 1000 # change if needed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    # Loading data
    full_states = np.loadtxt(train_path).astype(np.float32)

    train_states = full_states[:1200]
    test_states = full_states[1200:]

    t_train = (h * np.arange(len(train_states), dtype=np.float32)).reshape(-1, 1)
    t_test = (h * np.arange(len(train_states), len(full_states), dtype=np.float32)).reshape(-1, 1)

    # Normalize time
    t0 = t_train[0, 0]
    t1 = t_train[-1, 0]

    t_scale_value = t1 - t0

    tau_train = (t_train - t0) / t_scale_value

    # Normalize states
    z_mean_np = train_states.mean(axis=0, keepdims=True,)
    z_std_np = (train_states.std(axis=0, keepdims=True) + 1e-8)
    z_train_norm_np = normalize_z(train_states, z_mean_np, z_std_np)

    tau_data = torch.tensor(tau_train, dtype=torch.float32, device=device)
    z_data_norm = torch.tensor(z_train_norm_np, dtype=torch.float32, device=device)
    z_mean = torch.tensor(z_mean_np, dtype=torch.float32, device=device)
    z_std = torch.tensor(z_std_np, dtype=torch.float32, device=device)
    t_scale = torch.tensor(t_scale_value, dtype=torch.float32, device=device)

    model = LorentzPINN(width=128, depth=4).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-6)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs - warmup_epochs,
        eta_min=1e-6,
    )

    # Training
    loss_history = []
    print("\nTraining PINN...\n")

    for epoch in range(epochs):
        if epoch < warmup_epochs: # we warmup for 2000 epochs

            warmup_lr = base_lr * ((epoch + 1) / warmup_epochs)

            for g in optimizer.param_groups:
                g["lr"] = warmup_lr

        num_collocation = (num_collocation_multiplier * len(train_states))

        tau_random = torch.rand((num_collocation, 1), dtype=torch.float32, device=device)

        tau_f = torch.cat([tau_data, tau_random], dim=0)

        lambda_phys = min(1e-3, 1e-6 + epoch / 5000 * 1e-3)

        optimizer.zero_grad()

        (
            loss,
            data_loss,
            physics_loss,
            ic_loss,
            param_reg,
        ) = pinn_loss(
            model,
            tau_data,
            z_data_norm,
            tau_f,
            t_scale,
            z_mean,
            z_std,
            lambda_phys=lambda_phys,
        )

        loss.backward()

        # We clip the gradients to restrict their magnitude since the fields contain singularities
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        if epoch >= warmup_epochs:
            scheduler.step()

        loss_history.append(loss.item())

        # Print loss every 1000 epochs (change print_every if needed)
        if epoch % print_every == 0:
            with torch.no_grad():
                m_val = model.get_m().item()
                q_val = model.get_q().item()

                alpha_val = q_val / m_val

                current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"{epoch:6d} | "
                f"loss={loss.item():.4e} | "
                f"data={data_loss.item():.4e} | "
                f"phys={physics_loss.item():.4e} | "
                f"lr={current_lr:.2e} | "
                f"m={m_val:.6f} | "
                f"q={q_val:.6f} | "
                f"q/m={alpha_val:.6f}"
            )
            
    # Final learned parameters and ratio
    m_learned = model.get_m().item()
    q_learned = model.get_q().item()

    alpha_learned = q_learned / m_learned

    print("\nLearned parameters:")

    print("m =", m_learned)
    print("q =", q_learned)
    print("q/m =", alpha_learned)

    model.eval()

    with torch.no_grad():

        z_train_pred_norm = model(tau_data)

        z_train_pred = unnormalize_z(
            z_train_pred_norm,
            z_mean,
            z_std,
        )

        z_train_pred = (
            z_train_pred
            .cpu()
            .numpy()
        )

    train_mse = np.mean(
        (z_train_pred - train_states) ** 2
    )

    print("\nTrain MSE:", train_mse)

    # Test on the 300 remaining points in train.txt
    z0_test = test_states[0]

    test_steps = len(test_states) - 1

    test_pred = rk4_integrate(
        z0_test,
        steps=test_steps,
        h=h,
        m=m_learned,
        q=q_learned,
    )

    test_mse = np.mean((test_pred - test_states) ** 2)

    position_mse = np.mean(
        (test_pred[:, 2] - test_states[:, 2]) ** 2
        + (test_pred[:, 3] - test_states[:, 3]) ** 2
    )

    print("\nTest rollout results:")

    print("Full-state MSE:", test_mse)
    print("Position MSE:", position_mse)

    np.save(
        "train_prediction.npy",
        z_train_pred,
    )

    np.save(
        "test_prediction.npy",
        test_pred,
    )

    torch.save(
        model.state_dict(),
        "lorentz_pinn.pth",
    )

    plot_test_rollout(
        test_states,
        test_pred,
    )

    # Pointwise error
    pointwise_error = np.sum((test_pred - test_states)**2, axis=1,)
    time_steps = np.arange(len(pointwise_error))

    plt.figure()
    plt.plot(
        time_steps.flatten(),
        pointwise_error,
    )

    plt.xlabel("Steps ($h=0.1s$)")
    plt.ylabel("Pointwise Squared Error")
    plt.title("Pointwise Squared Error Over Time")
    plt.tight_layout()
    plt.savefig("task3_pointwise_error_steps.pdf")
    plt.figure()
    plt.semilogy(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig("task3_loss_history.pdf")

if __name__ == "__main__":
    main()