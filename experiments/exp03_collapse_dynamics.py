import copy
import math

import matplotlib.pyplot as plt
import torch

from exp02_jepa_collapse import Encoder, Predictor


def generate_data(rho, n=2048):
    x = torch.randn(n, 1)
    noise = torch.randn(n, 1)
    y = rho * x + math.sqrt(1 - rho**2) * noise
    return x, y


def measure(model, predictor, target_encoder, x, y):
    with torch.no_grad():
        z_context = model(x)
        z_target = target_encoder(y)
        z_pred = predictor(z_context)

        target_var = z_target.var(dim=0, unbiased=False).mean().item()
        pred_var = z_pred.var(dim=0, unbiased=False).mean().item()
        mse = ((z_pred - z_target) ** 2).mean().item()

    return target_var, pred_var, mse


def run_experiment(rho, mode, steps=1000):
    torch.manual_seed(42)

    x_train, y_train = generate_data(rho)
    x_eval, y_eval = generate_data(rho)

    context_encoder = Encoder()
    target_encoder = copy.deepcopy(context_encoder)
    predictor = Predictor()

    for p in target_encoder.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(
        list(context_encoder.parameters()) + list(predictor.parameters()),
        lr=1e-3,
    )

    tau = 0.99
    history = []

    for step in range(steps + 1):
        if step % 20 == 0:
            target_var, pred_var, mse = measure(
                context_encoder, predictor, target_encoder, x_eval, y_eval
            )
            history.append((step, target_var, pred_var, mse))

        if step == steps:
            break

        z_context = context_encoder(x_train)

        with torch.no_grad():
            z_target = target_encoder(y_train)

        z_pred = predictor(z_context)
        loss = ((z_pred - z_target) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if mode == "ema":
            with torch.no_grad():
                for p_t, p_c in zip(
                    target_encoder.parameters(), context_encoder.parameters()
                ):
                    p_t.mul_(tau).add_(p_c, alpha=1 - tau)

    return history


if __name__ == "__main__":
    for rho in [0.0, 0.5, 1.0]:
        plt.figure()

        for mode in ["frozen", "ema"]:
            history = run_experiment(rho, mode)

            steps, target_var, pred_var, mse = zip(*history)

            initial_var = target_var[0]
            ratio = [v / initial_var for v in target_var]

            plt.plot(steps, ratio, label=mode)

            print(
                f"rho={rho}, mode={mode}, "
                f"initial_var={initial_var:.6f}, "
                f"final_var={target_var[-1]:.6f}, "
                f"ratio={ratio[-1]:.6f}, "
                f"final_mse={mse[-1]:.6f}"
            )

        plt.xlabel("Training Step")
        plt.ylabel("Target Variance / Initial Variance")
        plt.title(f"Representation Dynamics (rho={rho})")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()