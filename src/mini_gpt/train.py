import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from mini_gpt.config import GPTConfig, TrainConfig
from mini_gpt.dataset import MemmapDataset
from mini_gpt.model import GPT
from mini_gpt.tokenizer import CharTokenizer


def get_lr(
    it: int,
    max_iters: int,
    learning_rate: float,
    warmup_iters: int,
    min_lr: float,
) -> float:
    """Cosine learning rate schedule avec warmup linéaire."""
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    assert 0.0 <= decay_ratio <= 1.0
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def configure_optimizers(
    model: GPT,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float] = (0.9, 0.95),
    device_type: str = "cuda",
) -> torch.optim.AdamW:
    """Configure AdamW avec weight decay sélectif (2D+ oui, 1D/biais/LayerNorm non)."""
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}

    decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]

    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    num_decay = sum(p.numel() for p in decay_params)
    num_nodecay = sum(p.numel() for p in nodecay_params)
    print(
        f"Paramètres avec decay: {num_decay:,} ({len(decay_params)} tenseurs) | "
        f"sans decay: {num_nodecay:,} ({len(nodecay_params)} tenseurs)"
    )

    use_fused = device_type == "cuda"
    optimizer = torch.optim.AdamW(
        optim_groups, lr=learning_rate, betas=betas, fused=use_fused
    )
    return optimizer


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_ds: MemmapDataset,
    val_ds: MemmapDataset,
    train_cfg: TrainConfig,
    block_size: int,
    ctx,
) -> dict[str, float]:
    """Évalue la loss moyenne sur les splits train et val."""
    out = {}
    model.eval()
    for split, ds in [("train", train_ds), ("val", val_ds)]:
        losses = torch.zeros(train_cfg.eval_iters)
        for k in range(train_cfg.eval_iters):
            x, y = ds.get_batch(train_cfg.batch_size, block_size, train_cfg.device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(
    data_dir: str | Path = "data",
    gpt_cfg: GPTConfig | None = None,
    train_cfg: TrainConfig | None = None,
) -> None:
    train_cfg = train_cfg or TrainConfig()
    data_dir = Path(data_dir)

    # Reproductibilité & optimisations CUDA
    torch.manual_seed(train_cfg.seed)
    device_type = "cuda" if "cuda" in train_cfg.device else "cpu"
    if device_type == "cuda":
        torch.cuda.manual_seed(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Contexte AMP (bfloat16 sur GPU compatible, no-op sur CPU)
    dtype = (
        torch.bfloat16
        if device_type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    ctx = (
        nullcontext()
        if device_type == "cpu"
        else torch.amp.autocast(device_type=device_type, dtype=dtype)
    )
    print(f"Device: {train_cfg.device} | Precision: {dtype}")

    # Chargement du tokenizer pour récupérer vocab_size dynamiquement
    tokenizer = CharTokenizer.load(data_dir / "tokenizer.json")
    if gpt_cfg is None:
        gpt_cfg = GPTConfig(vocab_size=tokenizer.vocab_size)
    else:
        gpt_cfg.vocab_size = tokenizer.vocab_size

    # Chargement des datasets memmap
    train_ds = MemmapDataset(data_dir, split="train")
    val_ds = MemmapDataset(data_dir, split="val")

    # Initialisation du modèle et de l'optimiseur
    model = GPT(gpt_cfg).to(train_cfg.device)
    print(f"Paramètres modèle (hors pos_emb): {model.get_num_params() / 1e6:.2f}M")

    optimizer = configure_optimizers(
        model,
        weight_decay=train_cfg.weight_decay,
        learning_rate=train_cfg.learning_rate,
        device_type=device_type,
    )

    # Paramètres du scheduler LR
    warmup_iters = max(1, int(0.05 * train_cfg.max_iters))
    min_lr = train_cfg.learning_rate * 0.1
    grad_clip = 1.0

    # Dossier de sauvegarde des checkpoints
    ckpt_path = Path(train_cfg.checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    t0 = time.time()
    for iter_num in range(train_cfg.max_iters + 1):
        # Mise à jour du learning rate
        lr = get_lr(
            iter_num,
            train_cfg.max_iters,
            train_cfg.learning_rate,
            warmup_iters,
            min_lr,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Évaluation périodique et sauvegarde du meilleur modèle
        if iter_num % train_cfg.eval_interval == 0 or iter_num == train_cfg.max_iters:
            losses = estimate_loss(
                model, train_ds, val_ds, train_cfg, gpt_cfg.block_size, ctx
            )
            dt = time.time() - t0
            print(
                f"Iter {iter_num:4d}/{train_cfg.max_iters} | "
                f"train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | "
                f"lr {lr:.2e} | {dt:.1f}s"
            )
            t0 = time.time()

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "gpt_config": gpt_cfg.__dict__,
                    "iter_num": iter_num,
                    "best_val_loss": best_val_loss,
                }
                torch.save(checkpoint, ckpt_path)
                print(f"  -> Nouveau meilleur checkpoint sauvegardé : {ckpt_path}")

        if iter_num == train_cfg.max_iters:
            break

        # Forward / Backward
        x, y = train_ds.get_batch(
            train_cfg.batch_size, gpt_cfg.block_size, train_cfg.device
        )
        with ctx:
            _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    print(f"Entraînement terminé. Meilleure val loss : {best_val_loss:.4f}")


if __name__ == "__main__":
    train()