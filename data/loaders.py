"""
GPU-resident CIFAR-10 loader for Windows (no DataLoader workers needed).

All 50,000 images are loaded, normalised, and moved to GPU once at session
start. Each DataLoader batch is a pure GPU tensor slice — zero CPU-GPU
transfer, zero PIL conversion, zero worker processes.

Memory: ~590 MB on GPU (well within the 4 GB T2000 VRAM).
"""

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms


CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR10_STD  = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# Pre-loading
# ---------------------------------------------------------------------------

def preload_cifar10(data_dir: str = "./data/cifar10", device: str = "cuda"):
    """
    Load all CIFAR-10 images into GPU memory as normalised float32 tensors.
    Returns (X_train, Y_train, X_test, Y_test) — all on `device`.
    Call once per session; pass the result to get_cifar10_loaders().
    """
    from torch.utils.data import DataLoader as TorchDL

    to_tensor = transforms.ToTensor()

    raw_train = datasets.CIFAR10(data_dir, train=True,  download=True, transform=to_tensor)
    raw_test  = datasets.CIFAR10(data_dir, train=False, download=True, transform=to_tensor)

    def collect(dataset):
        loader = TorchDL(dataset, batch_size=2000, num_workers=0, shuffle=False)
        Xs, Ys = [], []
        for x, y in loader:
            Xs.append(x)
            Ys.append(y)
        return torch.cat(Xs), torch.cat(Ys)

    print("  [Data] Loading CIFAR-10 → GPU...", end=" ", flush=True)
    X_tr, Y_tr = collect(raw_train)
    X_te, Y_te = collect(raw_test)

    # Normalise on CPU, then move everything to GPU once
    mean = CIFAR10_MEAN
    std  = CIFAR10_STD
    X_tr = ((X_tr.float() - mean) / std).to(device)
    X_te = ((X_te.float() - mean) / std).to(device)
    Y_tr = Y_tr.long().to(device)
    Y_te = Y_te.long().to(device)

    print(f"done.  train={tuple(X_tr.shape)}  test={tuple(X_te.shape)}  "
          f"GPU mem used: {torch.cuda.memory_allocated()/1e6:.0f} MB", flush=True)

    return X_tr, Y_tr, X_te, Y_te


# ---------------------------------------------------------------------------
# GPU augmentation
# ---------------------------------------------------------------------------

def _augment_batch(x: torch.Tensor) -> torch.Tensor:
    """
    Random horizontal flip + random crop.
    Flip: torch.where on GPU — zero CPU-GPU sync.
    Crop: offsets generated on CPU (no sync) then used as Python ints for indexing.
    """
    B = x.size(0)

    # Flip: mask generated and applied entirely on GPU — no .item(), no sync
    flip = (torch.rand(B, 1, 1, 1, device=x.device) < 0.5).expand_as(x)
    x = torch.where(flip, x.flip(-1), x)

    # Crop: generate offsets on CPU — .item() on a CPU tensor has zero GPU sync cost
    x = F.pad(x, [4, 4, 4, 4], mode="reflect")   # (B,3,40,40)
    top  = int(torch.randint(0, 8, (1,)))   # CPU tensor → no GPU sync
    left = int(torch.randint(0, 8, (1,)))   # CPU tensor → no GPU sync
    x = x[:, :, top:top + 32, left:left + 32]

    return x.contiguous()


# ---------------------------------------------------------------------------
# GPU-resident DataLoader
# ---------------------------------------------------------------------------

class GPUDataLoader:
    """
    A minimal DataLoader that serves batches directly from GPU tensors.
    No worker processes, no CPU-GPU transfers per batch.
    """

    def __init__(self, X: torch.Tensor, Y: torch.Tensor,
                 batch_size: int, shuffle: bool = False, augment: bool = False):
        self.X         = X
        self.Y         = Y
        self.batch_size = batch_size
        self.shuffle    = shuffle
        self.augment    = augment
        self.n          = len(Y)

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        idx = (torch.randperm(self.n, device=self.X.device)
               if self.shuffle else torch.arange(self.n, device=self.X.device))

        for start in range(0, self.n, self.batch_size):
            batch_idx = idx[start: start + self.batch_size]
            x = self.X[batch_idx]
            y = self.Y[batch_idx]
            if self.augment:
                x = _augment_batch(x)
            yield x, y


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_cifar10_loaders(batch_size: int,
                        X_train: torch.Tensor, Y_train: torch.Tensor,
                        X_test:  torch.Tensor, Y_test:  torch.Tensor,
                        val_split: float = 0.1):
    """
    Create GPU-resident loaders from pre-loaded tensors.
    Train loader augments; val and test loaders do not.
    """
    n       = len(Y_train)
    n_val   = int(n * val_split)
    n_train = n - n_val

    # Fixed split (same every call for reproducibility)
    generator = torch.Generator().manual_seed(42)
    perm      = torch.randperm(n, generator=generator)
    tr_idx    = perm[:n_train]
    va_idx    = perm[n_train:]

    train_loader = GPUDataLoader(X_train[tr_idx], Y_train[tr_idx],
                                 batch_size=batch_size, shuffle=True, augment=True)
    val_loader   = GPUDataLoader(X_train[va_idx], Y_train[va_idx],
                                 batch_size=512, shuffle=False, augment=False)
    test_loader  = GPUDataLoader(X_test, Y_test,
                                 batch_size=512, shuffle=False, augment=False)

    return train_loader, val_loader, test_loader
