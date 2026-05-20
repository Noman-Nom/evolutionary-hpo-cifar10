import copy
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 0.0):
        self.patience    = patience
        self.min_delta   = min_delta
        self.best_score  = None
        self.counter     = 0
        self.best_weights = None
        self.stop        = False

    def step(self, score: float, model: nn.Module) -> bool:
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score   = score
            self.best_weights = copy.deepcopy(model.state_dict())
            self.counter      = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop

    def restore(self, model: nn.Module):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


class ModelTrainer:
    """
    Trains a PyTorch model with:
      - Automatic Mixed Precision (AMP) on CUDA  → ~40% faster on Turing GPUs
      - Gradient clipping                         → stable training
      - Early stopping with best-weight restore
    """

    def __init__(self, model: nn.Module, device: torch.device,
                 optimizer: torch.optim.Optimizer,
                 scheduler=None, verbose: bool = False):
        self.model     = model.to(device)
        self.device    = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.verbose   = verbose
        self.criterion = nn.CrossEntropyLoss()

        # AMP only on CUDA — CPU training uses full precision
        self.use_amp = device.type == "cuda"
        self.scaler  = GradScaler("cuda", enabled=self.use_amp)

    def _run_epoch(self, loader: DataLoader, train: bool):
        self.model.train(train)

        # Accumulate on GPU — only .item() once at epoch end (2 syncs total vs 2/batch)
        total_loss = torch.zeros(1, device=self.device)
        correct    = torch.zeros(1, device=self.device, dtype=torch.long)
        total      = 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for x, y in loader:
                # Move to device only if not already there (GPU-resident data skips this)
                if x.device != self.device:
                    x = x.to(self.device, non_blocking=True)
                    y = y.to(self.device, non_blocking=True)

                with autocast("cuda", enabled=self.use_amp):
                    out  = self.model(x)
                    loss = self.criterion(out, y)

                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                # Stay on GPU — no .item() inside the loop
                total_loss += loss.detach() * y.size(0)
                correct    += (out.detach().argmax(1) == y).sum()
                total      += y.size(0)

        # Two .item() calls per epoch instead of two per batch
        return total_loss.item() / total, correct.item() / total

    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            max_epochs: int, patience: int = 20, print_every: int = 5):
        early_stop = EarlyStopping(patience=patience)
        history    = {"train_loss": [], "train_acc": [],
                      "val_loss":   [], "val_acc":   []}

        for epoch in range(1, max_epochs + 1):
            tr_loss, tr_acc = self._run_epoch(train_loader, train=True)
            vl_loss, vl_acc = self._run_epoch(val_loader,   train=False)

            if self.scheduler is not None:
                if isinstance(self.scheduler,
                              torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(vl_acc)
                else:
                    self.scheduler.step()

            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_loss"].append(vl_loss)
            history["val_acc"].append(vl_acc)

            # Always print every `print_every` epochs so user sees training is alive
            if epoch % print_every == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                print(f"    ep{epoch:3d}/{max_epochs} "
                      f"tr={tr_acc:.3f} val={vl_acc:.3f} lr={lr:.5f}")

            if early_stop.step(vl_acc, self.model):
                print(f"    early stop ep{epoch} "
                      f"best_val={early_stop.best_score:.4f}")
                break

        early_stop.restore(self.model)
        return history, early_stop.best_score

    def evaluate(self, test_loader: DataLoader) -> float:
        _, acc = self._run_epoch(test_loader, train=False)
        return acc
