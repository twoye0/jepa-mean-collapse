import copy
import math

import torch
import torch.nn.functional as F

from exp02_jepa_collapse import Encoder, Predictor


torch.manual_seed(42)
torch.set_num_threads(1)


def generate_data(rho, n=2048):
    x = torch.randn(n, 1)
    noise = torch.randn(n, 1)

    y = rho * x + math.sqrt(1 - rho**2) * noise

    return x, y


def representation_variance(z):
    return z.var(dim=0, unbiased=False).mean().item()


def linear_probe(train_z, train_y, test_z, test_y):
    """
    Fit a linear probe with a bias term.

    The encoder is frozen.
    The probe is fitted only on training data.
    """

    train_z = train_z.detach().double()
    test_z = test_z.detach().double()

    train_y = train_y.detach().double()
    test_y = test_y.detach().double()

    # Standardize using training statistics only.
    mean = train_z.mean(dim=0, keepdim=True)
    std = train_z.std(dim=0, unbiased=False, keepdim=True)

    std = std.clamp_min(1e-8)

    train_z = (train_z - mean) / std
    test_z = (test_z - mean) / std

    # Add bias column.
    train_features = torch.cat(
        [train_z, torch.ones(len(train_z), 1)],
        dim=1,
    )

    test_features = torch.cat(
        [test_z, torch.ones(len(test_z), 1)],
        dim=1,
    )

    # Least-squares solution.
    weights = torch.linalg.lstsq(
        train_features,
        train_y,
    ).solution

    predictions = test_features @ weights

    mse = F.mse_loss(predictions, test_y).item()

    baseline_mse = F.mse_loss(
        test_y.mean().expand_as(test_y),
        test_y,
    ).item()

    r2 = 1 - mse / baseline_mse

    return mse, r2


def evaluate_encoder(
    encoder,
    train_y,
    test_y,
):
    encoder.eval()

    with torch.no_grad():
        train_z = encoder(train_y)
        test_z = encoder(test_y)

    variance = representation_variance(test_z)

    probe_mse, probe_r2 = linear_probe(
        train_z,
        train_y,
        test_z,
        test_y,
    )

    return {
        "variance": variance,
        "probe_mse": probe_mse,
        "probe_r2": probe_r2,
    }


def run_experiment(rho, mode, seed=42):
    torch.manual_seed(seed)

    train_x, train_y = generate_data(rho)
    test_x, test_y = generate_data(rho)

    context_encoder = Encoder()
    target_encoder = copy.deepcopy(context_encoder)
    predictor = Predictor()

    for parameter in target_encoder.parameters():
        parameter.requires_grad_(False)

    optimizer = torch.optim.Adam(
        list(context_encoder.parameters())
        + list(predictor.parameters()),
        lr=1e-3,
    )

    initial = evaluate_encoder(
        target_encoder,
        train_y,
        test_y,
    )

    tau = 0.99

    context_encoder.train()
    predictor.train()

    for step in range(1000):
        z_x = context_encoder(train_x)

        with torch.no_grad():
            z_y = target_encoder(train_y)

        prediction = predictor(z_x)

        loss = F.mse_loss(prediction, z_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if mode == "ema":
            with torch.no_grad():
                for target_param, context_param in zip(
                    target_encoder.parameters(),
                    context_encoder.parameters(),
                ):
                    target_param.mul_(tau).add_(
                        context_param,
                        alpha=1 - tau,
                    )

    final = evaluate_encoder(
        target_encoder,
        train_y,
        test_y,
    )

    print(f"\nrho={rho}, mode={mode}")
    print("-" * 48)

    print(
        f"Initial variance : {initial['variance']:.6f}"
    )
    print(
        f"Final variance   : {final['variance']:.6f}"
    )

    print(
        f"Variance ratio   : "
        f"{final['variance'] / initial['variance']:.6f}"
    )

    print(
        f"Initial probe MSE: {initial['probe_mse']:.6f}"
    )
    print(
        f"Final probe MSE  : {final['probe_mse']:.6f}"
    )

    print(
        f"Initial probe R2 : {initial['probe_r2']:.6f}"
    )
    print(
        f"Final probe R2   : {final['probe_r2']:.6f}"
    )


if __name__ == "__main__":
    for rho in [0.0, 0.5, 1.0]:
        for mode in ["frozen", "ema"]:
            run_experiment(rho, mode)