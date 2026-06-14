import math
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import joblib
from torch.utils.data import DataLoader, TensorDataset
from dataPreProcessing import preprocess_data

ORIGINAL_DATA = 'nn.csv'
PREPROCESSED_DATA_PATH = 'preprocessed_data.csv'
SYNTHETIC_OUTPUT_PATH = 'nnn.csv'

NUM_SYNTHETIC_SAMPLES = 226
EPOCHS = 400
BATCH_SIZE = 32

TIMESTEPS = 700
BETA_START = 1e-4
BETA_END = 0.02

LAMBDA_CORR = 0.01
LR = 1e-3
LR_MIN = 1e-5


# ── Correlation penalty ────────────────────────────────────────────────────────

def correlation_penalty(predicted, target, lambda_corr=LAMBDA_CORR):
    """
    Penalises differences between the correlation matrices of predicted
    and target noise tensors.  Encourages the model to learn inter-feature
    covariance structure in addition to per-element accuracy.

    Args:
        predicted : (B, D) predicted noise tensor
        target    : (B, D) actual noise tensor
        lambda_corr: scalar weight for the penalty term

    Returns:
        Scalar penalty loss.
    """
    pred_centered = predicted - predicted.mean(dim=0, keepdim=True)
    tgt_centered = target - target.mean(dim=0, keepdim=True)

    pred_std = pred_centered.std(dim=0, keepdim=True).clamp(min=1e-8)
    tgt_std = tgt_centered.std(dim=0, keepdim=True).clamp(min=1e-8)

    pred_norm = pred_centered / pred_std
    tgt_norm = tgt_centered / tgt_std

    pred_corr = (pred_norm.T @ pred_norm) / predicted.shape[0]
    tgt_corr = (tgt_norm.T @ tgt_norm) / target.shape[0]

    return lambda_corr * nn.functional.mse_loss(pred_corr, tgt_corr)


# ── Diffusion model ────────────────────────────────────────────────────────────

class DiffusionModel(nn.Module):
    def __init__(self, model, timesteps=TIMESTEPS,
                 beta_start=BETA_START,
                 beta_end=BETA_END):
        super(DiffusionModel, self).__init__()

        self.model = model
        self.timesteps = timesteps

        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def forward_process(self, x0, t):
        noise = torch.randn_like(x0)

        sqrt_alphas_cumprod_t = torch.sqrt(
            self.alphas_cumprod[t]
        ).unsqueeze(1)

        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(
            1. - self.alphas_cumprod[t]
        ).unsqueeze(1)

        xt = (
            sqrt_alphas_cumprod_t * x0 +
            sqrt_one_minus_alphas_cumprod_t * noise
        )

        return xt, noise

    @torch.no_grad()
    def reverse_process(self, x_shape, device):
        xt = torch.randn(x_shape, device=device)

        for t in reversed(range(self.timesteps)):
            t_tensor = torch.full(
                (x_shape[0],),
                t,
                device=device,
                dtype=torch.long
            )

            predicted_noise = self.model(xt, t_tensor)

            alpha_t = self.alphas[t].to(device)
            alpha_cumprod_t = self.alphas_cumprod[t].to(device)

            if t > 0:
                alpha_cumprod_t_prev = self.alphas_cumprod[t - 1].to(device)
            else:
                alpha_cumprod_t_prev = torch.tensor(1.0, device=device)

            mean = (
                1 / torch.sqrt(alpha_t)
            ) * (
                xt -
                (
                    (1 - alpha_t) /
                    torch.sqrt(1 - alpha_cumprod_t)
                ) * predicted_noise
            )

            if t > 0:
                noise = torch.randn_like(xt)

                variance = torch.sqrt(
                    (
                        (1. - alpha_cumprod_t_prev) /
                        (1. - alpha_cumprod_t)
                    ) * self.betas[t].to(device)
                )

                xt = mean + variance * noise
            else:
                xt = mean

        return xt


# ── Time embeddings ────────────────────────────────────────────────────────────

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device

        half_dim = self.dim // 2

        denominator = max(half_dim - 1, 1)

        embeddings = math.log(10000) / denominator

        embeddings = torch.exp(
            torch.arange(half_dim, device=device) * -embeddings
        )

        embeddings = time[:, None].float() * embeddings[None, :]

        embeddings = torch.cat(
            (embeddings.sin(), embeddings.cos()),
            dim=-1
        )

        return embeddings


# ── Denoising network ──────────────────────────────────────────────────────────

class DenoisingModel(nn.Module):
    def __init__(self, input_dim, time_embedding_dim=128):
        super(DenoisingModel, self).__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embedding_dim),
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim)
        )

        self.fc1 = nn.Linear(input_dim + time_embedding_dim, 256)
        self.ln1 = nn.LayerNorm(256)

        self.fc2 = nn.Linear(256, 256)
        self.ln2 = nn.LayerNorm(256)

        self.fc3 = nn.Linear(256, 256)
        self.ln3 = nn.LayerNorm(256)

        self.out = nn.Linear(256, input_dim)

        self.act = nn.SiLU()

    def forward(self, x, t):
        t_embedding = self.time_mlp(t)

        h = torch.cat([x, t_embedding], dim=-1)

        h1 = self.act(self.ln1(self.fc1(h)))

        h2 = self.act(
            self.ln2(self.fc2(h1))
        ) + h1

        h3 = self.act(
            self.ln3(self.fc3(h2))
        ) + h2

        return self.out(h3)


# ── Training ───────────────────────────────────────────────────────────────────

def train_diffusion_model_pure(
    data_path=PREPROCESSED_DATA_PATH,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
):
    df = pd.read_csv(data_path)

    data = torch.tensor(
        df.values,
        dtype=torch.float32
    )

    dataset = TensorDataset(data)

    input_dim = data.shape[1]

    denoising_model = DenoisingModel(input_dim)

    diffusion_model = DiffusionModel(denoising_model)

    optimizer = optim.Adam(
        denoising_model.parameters(),
        lr=LR
    )

    # Cosine annealing: smoothly decays LR from LR down to LR_MIN over
    # all epochs, helping the model settle precisely without overshooting.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=LR_MIN
    )

    criterion = nn.MSELoss()

    for epoch in range(epochs):

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True
        )

        epoch_loss = 0.0

        for batch_tuple in loader:
            batch = batch_tuple[0]

            t = torch.randint(
                low=0,
                high=diffusion_model.timesteps,
                size=(batch.size(0),),
                device=batch.device
            ).long()

            t = torch.clamp(
                t,
                0,
                diffusion_model.timesteps - 1
            )

            xt, noise = diffusion_model.forward_process(batch, t)

            predicted_noise = denoising_model(xt, t)

            # Combined loss: per-element MSE + inter-feature correlation penalty
            mse_loss = criterion(predicted_noise, noise)
            corr_loss = correlation_penalty(predicted_noise, noise)
            loss = mse_loss + corr_loss

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            epoch_loss = loss.item()

        # Step the LR scheduler once per epoch
        scheduler.step()

        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {epoch_loss:.4f} "
            f"(MSE: {mse_loss.item():.4f}, Corr: {corr_loss.item():.4f}), "
            f"LR: {current_lr:.6f}"
        )

    return diffusion_model, input_dim


# ── Synthetic data generation ──────────────────────────────────────────────────

def generate_synthetic_data_pure(
    diffusion_model,
    num_samples,
    input_dim,
    output_path=SYNTHETIC_OUTPUT_PATH,
    scaler_path='scaler.pkl',
    original_data_path=ORIGINAL_DATA
):
    device = next(diffusion_model.parameters()).device

    synthetic_data_scaled_tensor = diffusion_model.reverse_process(
        (num_samples, input_dim),
        device
    )

    synthetic_data_scaled = (
        synthetic_data_scaled_tensor
        .detach()
        .cpu()
        .numpy()
    )

    scaler = joblib.load(scaler_path)

    synthetic_data_original_scale = scaler.inverse_transform(
        synthetic_data_scaled
    )

    original_df = pd.read_csv(original_data_path)

    df_synthetic = pd.DataFrame(
        synthetic_data_original_scale,
        columns=original_df.columns
    )

    for col in original_df.columns:

        orig_min = original_df[col].min()
        orig_max = original_df[col].max()

        lower_margin = 0.05 * abs(orig_min)
        upper_margin = 0.05 * abs(orig_max)

        lower_bound = orig_min - lower_margin
        upper_bound = orig_max + upper_margin

        if orig_min >= 0:
            lower_bound = max(0, lower_bound)

        df_synthetic[col] = np.clip(
            df_synthetic[col],
            lower_bound,
            upper_bound
        )

        if pd.api.types.is_integer_dtype(original_df[col]):
            df_synthetic[col] = (
                df_synthetic[col]
                .round()
                .astype(int)
            )

    df_synthetic.to_csv(output_path, index=False)

    print(f"Pure Synthetic data saved to {output_path}")



if __name__ == '__main__':

    preprocess_data(
        input_path=ORIGINAL_DATA,
        output_path=PREPROCESSED_DATA_PATH
    )

    diffusion_model, input_dim = train_diffusion_model_pure()

    generate_synthetic_data_pure(
        diffusion_model,
        NUM_SYNTHETIC_SAMPLES,
        input_dim,
        original_data_path=ORIGINAL_DATA
    )