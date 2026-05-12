import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from learner.nn.inn import INN
from learner.nn.sympnet import ESympNet
import random

# Random seed for reproducability
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the data
def load_data(train_path="train.txt"):
    data = np.loadtxt(train_path).astype(np.float32)

    train_data = data[:1200]
    test_data  = data[1200:1500]

    X_train, y_train = train_data[:-1], train_data[1:]
    X_test,  y_test  = test_data[:-1],  test_data[1:]

    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True) + 1e-8

    def norm(x):
        return (x - mean) / std

    return (
        torch.tensor(norm(X_train), device=device),
        torch.tensor(norm(y_train), device=device),
        torch.tensor(norm(X_test),  device=device),
        torch.tensor(norm(y_test),  device=device),
        mean,
        std,
        train_data,
        test_data
    )

# PNN built with an INN and ESympNet
class PNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.inn = INN(
            D=4,
            d=2,
            layers=4,
            sublayers=2,
            subwidth=64,
            activation='tanh',
            volume_preserving=False
        )

        self.sympnet = ESympNet(
            dim=4,
            latent_dim=4,
            layers=6,
            width=128,
            activation='tanh'
        )

    def forward(self, x):
        theta = self.inn.forward(x)
        phi = self.sympnet(theta)
        return self.inn.inverse(phi)

    def rollout(self, x0, steps):
        traj = [x0[0].detach().cpu().numpy()]
        x = x0.clone()

        for _ in range(steps):
            x = self.forward(x)
            traj.append(x[0].detach().cpu().numpy())

        return np.array(traj)

# Training
def train(model, X_train, y_train, X_val, y_val, epochs=20000, lr=1e-4):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=1000, 
        min_lr=1e-7
    )

    best_val = float("inf")

    for ep in range(epochs):
        model.train()

        pred = model(X_train)
        loss = F.mse_loss(pred, y_train)

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # validation
        if ep % 1000 == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val)
                val_loss = F.mse_loss(val_pred, y_val).item()

            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]["lr"]
            
            print(f"Epoch {ep:5d} | train={loss.item():.6f} | val={val_loss:.6f}")

            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), "best_pnn.pt")


# Plotting
def plot_trajectory(truth, pred, name="trajectory.pdf"):
    plt.figure()
    plt.plot(truth[:, 2], truth[:, 3], "b--", label="true")
    plt.plot(pred[:, 2], pred[:, 3], "r", label="pred")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.axis("equal")
    plt.title("Configuration Space: PNN on $(v, x)$ Data")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{name}.png")
    plt.close()

def plot_pointwise_error(truth, pred, name="pointwise_error"):
    err = (truth[:, 2] - pred[:, 2])**2 + (truth[:, 3] - pred[:, 3])**2
    
    t = np.arange(len(err))

    for scale in ['linear', 'log']:
        plt.figure()
        plt.plot(t, err)
        plt.xlabel("Steps ($h = 0.1s$)")
        plt.ylabel("Pointwise Squared Error")
        plt.title(f"Pointwise Squared Error Over Time")
        plt.yscale(scale)
        plt.tight_layout()
        plt.savefig(f"{name}_{scale}.png")
        plt.close()

# Finding the exact Poisson Matrix
def get_exact_poisson(x_phys):
    N = x_phys.shape[0]
    J_exact = torch.zeros((N, 4, 4), device=device)

    x1 = x_phys[:, 2]
    x2 = x_phys[:, 3]
    
    # B3(x) = sqrt(x1^2 + x2^2)
    B3 = torch.sqrt(x1**2 + x2**2)

    J_exact[:, 0, 1] = -B3
    J_exact[:, 1, 0] = B3
    J_exact[:, 0, 2] = -1.0
    J_exact[:, 1, 3] = -1.0
    J_exact[:, 2, 0] = 1.0
    J_exact[:, 3, 1] = 1.0

    return J_exact

# Finding the learned Poisson matrix
def get_learned_poisson(net, x_norm_batch, std_tensor):
    N = x_norm_batch.shape[0]
    
    J_can = torch.tensor([[ 0,  0,  1,  0],
                          [ 0,  0,  0,  1],
                          [-1,  0,  0,  0],
                          [ 0, -1,  0,  0]], dtype=torch.float32, device=device)

    J_learned = torch.zeros((N, 4, 4), device=device)
    
    std_t = torch.tensor(std_tensor, dtype=torch.float32, device=device)
    std_diag = torch.diag(std_t.squeeze())

    for i in range(N):
        x_i = x_norm_batch[i:i+1] 
        
        with torch.no_grad():
            theta_i = net.inn(x_i)
            
        theta_i.requires_grad_(True)
        x_recon = net.inn.inverse(theta_i)

        M = torch.zeros((4, 4), device=device)
        for j in range(4):
            grad_x = torch.autograd.grad(x_recon[0, j], theta_i, retain_graph=True)[0]
            M[j, :] = grad_x[0]

        J_norm = M @ J_can @ M.T
        J_phys = std_diag @ J_norm @ std_diag
        J_learned[i] = J_phys

    return J_learned

# Prints the exact and learned Poisson matrices at t = 0
def analyze_and_plot_poisson(net, X_val, truth_phys, std):
    print("\nExtracting Poisson Matrices at t=0...")
    
    truth_tensor = torch.tensor(truth_phys, device=device, dtype=torch.float32)
    
    # Calculate matrices
    J_exact = get_exact_poisson(truth_tensor)
    J_learned = get_learned_poisson(net, X_val, std)

    # Extract just the first time step (t=0)
    J_ex_0 = J_exact[0].detach().cpu().numpy()
    J_lr_0 = J_learned[0].detach().cpu().numpy()
    
    # Print side-by-side
    print("\nExact Poisson Matrix J(x)             Learned Poisson Matrix J(x)")
    print("-" * 37 + "   " + "-" * 37)
    
    for row_ex, row_lr in zip(J_ex_0, J_lr_0):
        # Format each number to 3 decimal places for clean alignment
        ex_str = " ".join([f"{val:8.3f}" for val in row_ex])
        lr_str = " ".join([f"{val:8.3f}" for val in row_lr])
        print(f"[{ex_str} ]   |   [{lr_str} ]")
    print()

if __name__ == "__main__":
    set_seed(42)
    
    X_train, y_train, X_val, y_val, mean, std, train_raw, test_raw = load_data()

    net = PNN().to(device)

    print("Training...")
    train(net, X_train, y_train, X_val, y_val, epochs=50000)

    net.load_state_dict(torch.load("best_pnn.pt"))

    print("Evaluating rollout...")
    net.eval()

    with torch.no_grad():
        pred_traj = net.rollout(
            X_val[0:1],
            steps=len(test_raw) - 1
        )

    # unnormalize
    pred_traj = pred_traj * std + mean
    truth = test_raw

    plot_trajectory(truth, pred_traj, "task2_trajectory")
    plot_pointwise_error(truth, pred_traj, "task2_pointwise_error")
    analyze_and_plot_poisson(net, X_val, test_raw[:-1], std)
    print("Done.")