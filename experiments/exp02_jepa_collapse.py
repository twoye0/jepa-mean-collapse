import copy
import math

import torch
import torch.nn as nn

torch.manual_seed(42)


# 1. Dataset
def generate_data(rho, n=10000):
    x = torch.randn(n, 1)
    noise = torch.randn(n, 1)
    y = rho * x + math.sqrt(1 - rho**2) * noise
    return x, y


# 2. Encoder
class Encoder(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, dim),
        )

    def forward(self, x):
        return self.net(x)


# 3. Predictor
class Predictor(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(),
            nn.Linear(64, dim),
        )

    def forward(self, z):
        return self.net(z)


# 4. Experiment
def run_experiment(rho, target_mode, steps=2000):
    x_train, y_train = generate_data(rho)
    x_test, y_test = generate_data(rho)

    context_encoder = Encoder()
    target_encoder = copy.deepcopy(context_encoder)
    predictor = Predictor()

    for p in target_encoder.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(
        list(context_encoder.parameters())
        + list(predictor.parameters()),
        lr=1e-3,
    )

    tau = 0.99

    for step in range(steps):
        z_context = context_encoder(x_train)

        with torch.no_grad():
            z_target = target_encoder(y_train)

        z_prediction = predictor(z_context)

        loss = ((z_prediction - z_target) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if target_mode == "ema":
            with torch.no_grad():
                for p_target, p_context in zip(
                    target_encoder.parameters(),
                    context_encoder.parameters(),
                ):
                    p_target.data.mul_(tau).add_(
                        p_context.data, alpha=1 - tau
                    )

    # 5. Evaluation
    with torch.no_grad():
        z_context = context_encoder(x_test)
        z_target = target_encoder(y_test)
        z_prediction = predictor(z_context)

        target_variance = z_target.var(
            dim=0, unbiased=False
        ).mean().item()

        prediction_variance = z_prediction.var(
            dim=0, unbiased=False
        ).mean().item()

        mse = ((z_prediction - z_target) ** 2).mean().item()

        # Baseline mean estimated from training targets
        target_train = target_encoder(y_train)
        target_mean = target_train.mean(dim=0, keepdim=True)

        mean_mse = (
            (z_target - target_mean) ** 2
        ).mean().item()

    return target_variance, prediction_variance, mse, mean_mse


if __name__ == "__main__":
    for mode in ["frozen", "ema"]:
        print(f"\n===== Target Mode: {mode} =====")

        for rho in [0.0, 0.5, 1.0]:
            target_var, pred_var, mse, mean_mse = run_experiment(
                rho, mode
            )

            print(f"\nrho = {rho}")
            print(f"Target Variance     : {target_var:.6f}")
            print(f"Prediction Variance : {pred_var:.6f}")
            print(f"Prediction MSE      : {mse:.6f}")
            print(f"Mean Baseline MSE   : {mean_mse:.6f}")