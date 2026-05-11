import torch
import numpy as np
import learner as ln
import matplotlib.pyplot as plt
import random

# Random seed for reproducability
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

# Load data
class LoadData(ln.data.Data):
    def __init__(self, filepath='train.txt', h=0.1, train_num=1200, test_num=300):
        super().__init__()
        self.h = h
        raw_data = np.loadtxt(filepath)

        X_all = raw_data[:-1, :]
        Y_all = raw_data[1:, :]

        self.X_train = X_all[:train_num]
        self.y_train = Y_all[:train_num]

        self.X_test = X_all[train_num : train_num + test_num]
        self.y_test = Y_all[train_num : train_num + test_num]

# Plot metrics
def evaluate_and_plot(model, dataset):
    model.eval()
    device = next(model.parameters()).device
    
    true_states = dataset.y_test.clone().detach()
    test_num = true_states.shape[0] 
    
    current_state = dataset.X_test[0].clone().detach().unsqueeze(0).to(device)
    predicted_states = []

    with torch.no_grad(): 
        for _ in range(test_num):
            next_state = model(current_state)
            predicted_states.append(next_state.cpu().numpy()[0])
            current_state = next_state
            
    predicted_states = np.array(predicted_states)
    true_states = true_states.cpu().numpy()
    
    true_z1, true_z2 = true_states[:, 2], true_states[:, 3]
    pred_z1, pred_z2 = predicted_states[:, 2], predicted_states[:, 3]
    
    squared_error = (true_z1 - pred_z1)**2 + (true_z2 - pred_z2)**2
    time_steps = np.arange(test_num)
    
    # Configuration space plot
    plt.figure(figsize=(8, 6))
    plt.plot(true_z1, true_z2, label='True Trajectory $x(t)$', color='black', linestyle='--')
    plt.plot(pred_z1, pred_z2, label='Predicted Trajectory $\\tilde{x}(t)$', color='red', alpha=0.7)
    plt.title("Configuration Space: SympNet on $(v, x)$ Data")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.legend()
    plt.grid(True)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig('task1_trajectory_LA.pdf')
    plt.close()
    
    # Error plot
    for scale in ['linear', 'log']:
        plt.figure(figsize=(8, 6))
        plt.plot(time_steps, squared_error, color='blue')
        plt.title("Pointwise Squared Error over Time")
        plt.xlabel("Steps ($h = 0.1s$)")
        plt.ylabel("$||x(t_i) - \\tilde{x}(t_i)||^2$")
        plt.yscale(scale) 
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.savefig(f'task1_error_LA_{scale}.pdf')
        plt.close()


def main():
    set_seed(42)
    device = 'gpu' if torch.cuda.is_available() else 'cpu'
    h = 0.1
    train_num = 1200
    test_num = 300

    print("Loading Charged Particle data...")
    data = LoadData(filepath='train.txt', h=h, train_num=train_num, test_num=test_num)

    net_type = 'G' # Change if needed
    SympLayers = 3
    SympDepth = 2                                                                   
    Glayers = 5
    Gwidth = 50
    activation = 'sigmoid'

    if net_type == 'LA':
        net = ln.nn.LASympNet(data.dim, SympLayers, SympDepth, activation)
    elif net_type == 'G':
        net = ln.nn.GSympNet(data.dim, Glayers, Gwidth, activation)

    args = {
        'data': data,
        'net': net,
        'criterion': 'MSE',
        'optimizer': 'adam',
        'lr': 0.001,
        'iterations': 50000, 
        'batch_size': None,
        'print_every': 1000,
        'save': True,
        'callback': None,
        'dtype': 'float',
        'device': device
    }

    print(f"Initializing {net_type}-SympNet training...")
    ln.Brain.Init(**args)
    ln.Brain.Run()
    ln.Brain.Restore()
    ln.Brain.Output()

    print("Generating plots...")
    evaluate_and_plot(ln.Brain.Best_model(), data)
    print("Done")

if __name__ == '__main__':
    main()