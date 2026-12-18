from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 65      # Mis à jour dynamiquement par le tokenizer
    block_size: int = 256     # Longueur maximale de contexte (T)
    n_layer: int = 6          # Nombre de blocs Transformer
    n_head: int = 6           # Nombre de têtes d'attention (n_embd % n_head == 0)
    n_embd: int = 384         # Dimension d'embedding (C)
    dropout: float = 0.1      # Régularisation (0.0 en inférence)
    bias: bool = False        # Sans biais dans Linear/LayerNorm (plus propre et rapide)


@dataclass
class TrainConfig:
    batch_size: int = 32
    max_iters: int = 3000
    eval_interval: int = 300
    eval_iters: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 1e-1
    device: str = "cuda"
    checkpoint_path: str = "checkpoints/mini_gpt.pt"
    seed: int = 42