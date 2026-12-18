from pathlib import Path
import numpy as np
import torch


class MemmapDataset:
    """Lecteur de dataset tokenisé stocké en binaire (.bin) via numpy.memmap."""

    def __init__(self, data_dir: str | Path, split: str = "train", dtype=np.uint16):
        self.data_path = Path(data_dir) / f"{split}.bin"
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {self.data_path}. "
                "Lance d'abord le script de préparation des données."
            )
        self.data = np.memmap(self.data_path, dtype=dtype, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(
        self, batch_size: int, block_size: int, device: str | torch.device = "cuda"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne un batch (x, y) de shape (batch_size, block_size)."""
        max_start = len(self.data) - block_size - 1
        if max_start <= 0:
            raise ValueError(
                f"Dataset trop petit ({len(self.data)} tokens) pour block_size={block_size}."
            )

        ix = torch.randint(0, max_start, (batch_size,))
        x = torch.stack(
            [
                torch.from_numpy((self.data[i : i + block_size]).astype(np.int64))
                for i in ix
            ]
        )
        y = torch.stack(
            [
                torch.from_numpy(
                    (self.data[i + 1 : i + 1 + block_size]).astype(np.int64)
                )
                for i in ix
            ]
        )

        if str(device).startswith("cuda"):
            # Transfert asynchrone plus rapide vers le GPU
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
            y = y.to(device)

        return x, y