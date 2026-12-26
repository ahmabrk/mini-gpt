import argparse
import math
from collections.abc import Sequence
from mini_gpt.config import GPTConfig, TrainConfig


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(
            f"Expected a positive integer, received {number}"
        )
    return number

def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(
            f"Expected a positive finite number, received {number}"
        )
    return number

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-gpt",
        description="CLI pour entraîner et tester Mini-GPT en PyTorch.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Sous-commande : train
    train_parser = subparsers.add_parser(
        "train", help="Lance l'entraînement du modèle."
    )
    train_parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Dossier contenant train.bin, val.bin et tokenizer.json.",
    )
    train_parser.add_argument(
        "--max-iters",
        type=positive_int,
        default=3000,
        help="Nombre total d'itérations d'entraînement.",
    )
    train_parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=32,
        help="Taille du batch.",
    )
    train_parser.add_argument(
        "--lr",
        type=positive_float,
        default=3e-4,
        help="Learning rate maximal.",
    )
    train_parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device PyTorch ('cuda' ou 'cpu').",
    )
    train_parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/mini_gpt.pt",
        help="Chemin de sauvegarde du meilleur checkpoint.",
    )

    # Sous-commande : generate
    gen_parser = subparsers.add_parser(
        "generate", help="Génère du texte à partir d'un checkpoint."
    )
    gen_parser.add_argument(
        "--prompt",
        type=str,
        default="ROMEO:",
        help="Texte d'amorce pour la génération.",
    )
    gen_parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/mini_gpt.pt",
        help="Chemin vers le checkpoint .pt.",
    )
    gen_parser.add_argument(
        "--tokenizer",
        type=str,
        default="data/tokenizer.json",
        help="Chemin vers le fichier tokenizer.json.",
    )
    gen_parser.add_argument(
        "--max-new-tokens",
        type=positive_int,
        default=300,
        help="Nombre de nouveaux caractères/tokens à générer.",
    )
    gen_parser.add_argument(
        "--temperature",
        type=positive_float,
        default=0.8,
        help="Température d'échantillonnage.",
    )
    gen_parser.add_argument(
        "--top-k",
        type=positive_int,
        default=40,
        help="Limite l'échantillonnage aux top-k tokens (0 pour désactiver).",
    )
    gen_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device PyTorch ('cuda' ou 'cpu'). Auto-détecté si omis.",
    )
    gen_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Graine aléatoire optionnelle.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:

    parser = build_parser()

    args = parser.parse_args(argv)

    if args.command == "train":
        from mini_gpt.train import train

        train_cfg = TrainConfig(
            batch_size=args.batch_size,
            max_iters=args.max_iters,
            learning_rate=args.lr,
            device=args.device,
            checkpoint_path=args.checkpoint,
        )
        train(data_dir=args.data_dir, gpt_cfg=GPTConfig(), train_cfg=train_cfg)

    elif args.command == "generate":
        from mini_gpt.generate import generate_text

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