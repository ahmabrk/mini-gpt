import argparse
from pathlib import Path

import torch

from mini_gpt.config import GPTConfig
from mini_gpt.model import GPT
from mini_gpt.tokenizer import CharTokenizer


def load_model(
    checkpoint_path: str | Path,
    device: str = "cuda",
) -> tuple[GPT, GPTConfig]:
    """Charge un modèle GPT depuis un checkpoint .pt."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {ckpt_path}. Lance d'abord l'entraînement."
        )

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    gpt_cfg = GPTConfig(**checkpoint["gpt_config"])

    model = GPT(gpt_cfg)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, gpt_cfg


def generate_text(
    prompt: str = "\n",
    checkpoint_path: str | Path = "checkpoints/mini_gpt.pt",
    tokenizer_path: str | Path = "data/tokenizer.json",
    max_new_tokens: int = 300,
    temperature: float = 0.8,
    top_k: int | None = 40,
    device: str | None = None,
    seed: int | None = None,
) -> str:
    """Génère du texte à partir d'un prompt et d'un checkpoint sauvegardé."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if seed is not None:
        torch.manual_seed(seed)
        if "cuda" in device:
            torch.cuda.manual_seed(seed)

    tokenizer = CharTokenizer.load(tokenizer_path)
    model, _ = load_model(checkpoint_path, device=device)

    # Encodage du prompt (filtrage simple des caractères hors vocabulaire)
    if not prompt:
        prompt = "\n"
    encoded = [tokenizer.stoi[c] for c in prompt if c in tokenizer.stoi]
    if not encoded:
        encoded = [0]

    idx = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        output_ids = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k if top_k and top_k > 0 else None,
        )

    return tokenizer.decode(output_ids[0].tolist())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Génère du texte à partir d'un checkpoint Mini-GPT."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="ROMEO:",
        help="Texte d'amorce pour la génération.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/mini_gpt.pt",
        help="Chemin vers le checkpoint .pt.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="data/tokenizer.json",
        help="Chemin vers le fichier tokenizer.json.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=300,
        help="Nombre de nouveaux caractères/tokens à générer.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Température d'échantillonnage (plus bas = plus conservateur).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Limite l'échantillonnage aux top-k tokens (0 pour désactiver).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device PyTorch ('cuda' ou 'cpu'). Auto-détecté si omis.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Graine aléatoire optionnelle pour des générations reproductibles.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = generate_text(
        prompt=args.prompt,
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
        seed=args.seed,
    )
    print(text)


if __name__ == "__main__":
    main()