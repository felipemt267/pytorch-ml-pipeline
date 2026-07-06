"""
Pipeline de Machine Learning em PyTorch - Template de Produção
================================================================

Este script reúne as funções essenciais que empresas costumam usar em
projetos reais de Machine Learning com PyTorch:

  1. Reprodutibilidade (seed fixa)
  2. Detecção automática de device (GPU/CPU/MPS)
  3. Dataset e DataLoader customizados
  4. Modelo flexível (MLP configurável, fácil de adaptar)
  5. Treinamento com validação
  6. Early Stopping (parada antecipada)
  7. Checkpointing (salvar o melhor modelo)
  8. Learning Rate Scheduler
  9. Gradient Clipping (evita explosão de gradiente)
 10. Métricas: acurácia, precisão, recall, F1, matriz de confusão
 11. Logging estruturado do treino
 12. Função de inferência (predict)
 13. Salvar/carregar modelo para produção (deploy)

Basta ajustar a classe `MLPClassifier` e os dados de entrada para o seu caso.
"""

import os
import json
import random
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# --------------------------------------------------------------------------- #
# 1. LOGGING
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ml_pipeline")


# --------------------------------------------------------------------------- #
# 2. REPRODUTIBILIDADE
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    """Fixa a seed em todas as bibliotecas relevantes para resultados reprodutíveis."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# 3. DEVICE (GPU/CPU/MPS)
# --------------------------------------------------------------------------- #
def get_device() -> torch.device:
    """Detecta automaticamente o melhor device disponível."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():  # Apple Silicon
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Usando device: {device}")
    return device


# --------------------------------------------------------------------------- #
# 4. CONFIGURAÇÃO (centraliza hiperparâmetros, como empresas costumam fazer)
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    input_dim: int
    num_classes: int
    hidden_dims: list = field(default_factory=lambda: [128, 64])
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 100
    patience: int = 10          # paciência do early stopping
    grad_clip: float = 1.0
    val_split: float = 0.2
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "best_model.pt"


# --------------------------------------------------------------------------- #
# 5. DATASET CUSTOMIZADO
# --------------------------------------------------------------------------- #
class TabularDataset(Dataset):
    """Dataset genérico para dados tabulares (features numéricas + rótulo)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# --------------------------------------------------------------------------- #
# 6. MODELO (MLP configurável)
# --------------------------------------------------------------------------- #
class MLPClassifier(nn.Module):
    """
    Rede neural totalmente conectada (MLP) configurável.
    Fácil de adaptar: basta mudar hidden_dims ou trocar por Conv/RNN/Transformer
    mantendo o resto do pipeline igual.
    """

    def __init__(self, input_dim: int, hidden_dims: list, num_classes: int, dropout: float = 0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# 7. EARLY STOPPING
# --------------------------------------------------------------------------- #
class EarlyStopping:
    """Interrompe o treino se a métrica de validação não melhorar por `patience` épocas."""

    def __init__(self, patience: int = 10, mode: str = "min", delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.best_score: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def step(self, metric: float) -> bool:
        if self.best_score is None:
            self.best_score = metric
            return True  # é o melhor até agora -> salvar checkpoint

        improved = (
            metric < self.best_score - self.delta
            if self.mode == "min"
            else metric > self.best_score + self.delta
        )

        if improved:
            self.best_score = metric
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False


# --------------------------------------------------------------------------- #
# 8. MÉTRICAS
# --------------------------------------------------------------------------- #
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula as métricas mais usadas em classificação."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# --------------------------------------------------------------------------- #
# 9. CHECKPOINTING (salvar/carregar modelo)
# --------------------------------------------------------------------------- #
def save_checkpoint(model: nn.Module, config: TrainConfig, metrics: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.__dict__,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: str, model: nn.Module, map_location=None) -> dict:
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


# --------------------------------------------------------------------------- #
# 10. TREINADOR (Trainer) — encapsula todo o loop de treino/validação
# --------------------------------------------------------------------------- #
class Trainer:
    def __init__(self, model: nn.Module, config: TrainConfig, device: torch.device):
        self.model = model.to(device)
        self.config = config
        self.device = device

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=config.patience // 2
        )
        self.early_stopping = EarlyStopping(patience=config.patience, mode="min")

        self.checkpoint_path = os.path.join(config.checkpoint_dir, config.checkpoint_name)
        self.history = {"train_loss": [], "val_loss": [], "val_metrics": []}

    def _run_epoch(self, loader: DataLoader, train: bool = True):
        self.model.train() if train else self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                if train:
                    self.optimizer.zero_grad()

                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)

                if train:
                    loss.backward()
                    # Gradient clipping: evita explosão de gradiente
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                    self.optimizer.step()

                total_loss += loss.item() * X_batch.size(0)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())

        avg_loss = total_loss / len(loader.dataset)
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
        return avg_loss, metrics

    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        logger.info("Iniciando treinamento...")
        for epoch in range(1, self.config.epochs + 1):
            train_loss, train_metrics = self._run_epoch(train_loader, train=True)
            val_loss, val_metrics = self._run_epoch(val_loader, train=False)

            self.scheduler.step(val_loss)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_metrics"].append(val_metrics)

            logger.info(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['f1']:.4f}"
            )

            is_best = self.early_stopping.step(val_loss)
            if is_best:
                save_checkpoint(self.model, self.config, val_metrics, self.checkpoint_path)
                logger.info(f"  -> Novo melhor modelo salvo em {self.checkpoint_path}")

            if self.early_stopping.should_stop:
                logger.info(f"Early stopping ativado na época {epoch}.")
                break

        logger.info("Treinamento finalizado.")
        return self.history


# --------------------------------------------------------------------------- #
# 11. INFERÊNCIA / PREDIÇÃO (uso em produção)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    """Recebe features novas (numpy array) e devolve as classes previstas."""
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    outputs = model(X_tensor)
    preds = torch.argmax(outputs, dim=1)
    return preds.cpu().numpy()


# --------------------------------------------------------------------------- #
# 12. EXEMPLO DE USO COMPLETO (dados sintéticos)
# --------------------------------------------------------------------------- #
def main():
    # ---- 1. Configuração ----
    config = TrainConfig(input_dim=20, num_classes=3, epochs=50, patience=8)
    set_seed(config.seed)
    device = get_device()

    # ---- 2. Dados (substitua por seus dados reais) ----
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=2000,
        n_features=config.input_dim,
        n_informative=15,
        n_classes=config.num_classes,
        random_state=config.seed,
    )

    dataset = TabularDataset(X, y)
    val_size = int(len(dataset) * config.val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(config.seed),
    )

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    # ---- 3. Modelo ----
    model = MLPClassifier(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes,
        dropout=config.dropout,
    )

    # ---- 4. Treinamento ----
    trainer = Trainer(model, config, device)
    history = trainer.fit(train_loader, val_loader)

    # ---- 5. Carregar o melhor modelo salvo e validar ----
    best_model = MLPClassifier(
        input_dim=config.input_dim,
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes,
        dropout=config.dropout,
    ).to(device)
    checkpoint = load_checkpoint(trainer.checkpoint_path, best_model, map_location=device)
    logger.info(f"Métricas do melhor modelo: {checkpoint['metrics']}")

    # ---- 6. Exemplo de inferência (produção) ----
    sample = X[:5]
    predictions = predict(best_model, sample, device)
    logger.info(f"Predições de exemplo: {predictions}")

    # ---- 7. Matriz de confusão no conjunto de validação ----
    X_val, y_val = [], []
    for xb, yb in val_loader:
        X_val.append(xb.numpy())
        y_val.append(yb.numpy())
    X_val, y_val = np.concatenate(X_val), np.concatenate(y_val)
    y_pred_val = predict(best_model, X_val, device)
    cm = confusion_matrix(y_val, y_pred_val)
    logger.info(f"Matriz de confusão:\n{cm}")

    # ---- 8. Salvar histórico de treino ----
    with open(os.path.join(config.checkpoint_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
