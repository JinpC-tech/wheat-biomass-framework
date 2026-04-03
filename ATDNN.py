import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Tuple, List
import logging
from dataclasses import dataclass
from torch.amp import autocast, GradScaler
from sklearn.preprocessing import StandardScaler
import os
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log", mode='w')
    ]
)

@dataclass
class ModelConfig:
    input_dim: int
    hidden_dim: int = None
    output_dim: int = 1
    dropout_rate: float = 0.3
    learning_rate: float = 0.0005
    batch_size: int = 16
    epochs: int = 300
    patience: int = 30
    num_attention_heads: int = 4
    attention_embed_dim: int = 64

    def __post_init__(self):
        if self.attention_embed_dim % self.num_attention_heads != 0:
            self.attention_embed_dim = (
                (self.attention_embed_dim // self.num_attention_heads) + 1
            ) * self.num_attention_heads
            logging.info(f"attention_embed_dim adjusted to {self.attention_embed_dim}")

        if self.hidden_dim is None:
            self.hidden_dim = max(64, self.input_dim * 2)


class SpectraDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.targets[idx]


class MultiHeadAttentionLayer(nn.Module):
    def __init__(self, input_dim: int, num_heads: int = 4, embed_dim: int = 64):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.input_proj  = nn.Linear(1, embed_dim)
        self.attn        = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.output_proj = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.unsqueeze(2)
        x = self.input_proj(x)
        out, weights = self.attn(x, x, x)
        out = self.output_proj(out)
        out = out.squeeze(2)
        return out, weights


class ATDNN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        self.attention_before = MultiHeadAttentionLayer(
            config.input_dim, config.num_attention_heads, config.attention_embed_dim
        )

        self.feature_extractor = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.BatchNorm1d(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate)
        )

        self.attention_middle = MultiHeadAttentionLayer(
            config.hidden_dim, config.num_attention_heads, config.attention_embed_dim
        )

        self.feature_processor = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.BatchNorm1d(config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate)
        )

        self.regressor = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_dim, config.output_dim)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        attention_weights = []

        x, w1 = self.attention_before(x)
        attention_weights.append(w1)
        x = self.feature_extractor(x)

        x, w2 = self.attention_middle(x)
        attention_weights.append(w2)
        residual = x
        x = self.feature_processor(x)
        x = x + residual

        x = self.regressor(x)
        return x, attention_weights


class ModelTrainer:
    def __init__(self, model: nn.Module, config: ModelConfig, device: torch.device):
        self.model     = model
        self.config    = config
        self.device    = device
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', patience=5, factor=0.5)
        self.use_amp   = device.type == 'cuda'
        self.scaler    = GradScaler(enabled=self.use_amp)

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_loss  = 0
        predictions = []
        targets     = []

        for features, batch_targets in train_loader:
            features      = features.to(self.device)
            batch_targets = batch_targets.to(self.device)

            self.optimizer.zero_grad()
            with autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs, _ = self.model(features)
                loss = self.criterion(outputs, batch_targets)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            predictions.extend(outputs.detach().cpu().numpy())
            targets.extend(batch_targets.cpu().numpy())

        avg_loss = total_loss / len(train_loader)
        r2       = r2_score(np.array(targets).flatten(), np.array(predictions).flatten())
        return avg_loss, r2

    def validate(self, val_loader: DataLoader) -> Tuple[float, float, np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss  = 0
        predictions = []
        targets     = []

        with torch.no_grad():
            for features, batch_targets in val_loader:
                features      = features.to(self.device)
                batch_targets = batch_targets.to(self.device)
                with autocast(device_type=self.device.type, enabled=self.use_amp):
                    outputs, _ = self.model(features)
                    loss       = self.criterion(outputs, batch_targets)

                total_loss += loss.item()
                predictions.extend(outputs.cpu().numpy())
                targets.extend(batch_targets.cpu().numpy())

        predictions = np.array(predictions).flatten()
        targets     = np.array(targets).flatten()
        avg_loss    = total_loss / len(val_loader)
        r2          = r2_score(targets, predictions)
        return avg_loss, r2, predictions, targets


def prepare_data(
    data: pd.DataFrame, config: ModelConfig
) -> Tuple[DataLoader, DataLoader, DataLoader, StandardScaler]:
    data = data.sort_values('Year').reset_index(drop=True)

    train_val_data = data[data['Year'] <= 2020]
    test_data      = data[data['Year'] > 2020]

    feature_cols = [col for col in data.columns if col not in ['Year', 'AGB']]

    train_val_features = train_val_data[feature_cols].values
    train_val_targets  = train_val_data['AGB'].values
    train_val_years    = train_val_data['Year'].values

    test_features = test_data[feature_cols].values
    test_targets  = test_data['AGB'].values

    feature_scaler     = StandardScaler()
    train_val_features = feature_scaler.fit_transform(train_val_features)
    test_features      = feature_scaler.transform(test_features)

    train_features, val_features, train_targets, val_targets = train_test_split(
        train_val_features,
        train_val_targets,
        test_size=0.2,
        random_state=42,
        stratify=train_val_years
    )

    train_loader = DataLoader(SpectraDataset(train_features, train_targets),
                              batch_size=config.batch_size, shuffle=True)
    val_loader   = DataLoader(SpectraDataset(val_features, val_targets),
                              batch_size=config.batch_size)
    test_loader  = DataLoader(SpectraDataset(test_features, test_targets),
                              batch_size=config.batch_size)

    return train_loader, val_loader, test_loader, feature_scaler


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    os.makedirs('models',  exist_ok=True)
    os.makedirs('results', exist_ok=True)

    try:
        data = pd.read_excel('selected_features.xlsx')
        logging.info(f"Data loaded successfully. Shape: {data.shape}")

        config = ModelConfig(input_dim=data.drop(columns=['Year', 'AGB']).shape[1])

        train_loader, val_loader, test_loader, _ = prepare_data(data, config)

        model   = ATDNN(config).to(device)
        trainer = ModelTrainer(model, config, device)

        best_val_r2      = -float('inf')
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], 'train_r2': [], 'val_r2': []}

        logging.info("Starting training...")

        for epoch in range(config.epochs):
            train_loss, train_r2   = trainer.train_epoch(train_loader)
            val_loss, val_r2, _, _ = trainer.validate(val_loader)

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_r2'].append(train_r2)
            history['val_r2'].append(val_r2)

            trainer.scheduler.step(val_loss)

            if val_r2 > best_val_r2:
                best_val_r2      = val_r2
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': trainer.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_r2':   val_r2,
                    'config':   config
                }, 'models/best_model.pth')
            else:
                patience_counter += 1

            if epoch % 10 == 0:
                logging.info(f"Epoch {epoch}: Train R2={train_r2:.4f}, Val R2={val_r2:.4f}")

            if patience_counter >= config.patience:
                logging.info(f"Early stopping at epoch {epoch}")
                break

        checkpoint = torch.load('models/best_model.pth', weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])

        train_loss, train_r2, train_pred, train_actual = trainer.validate(train_loader)
        val_loss,   val_r2,   val_pred,   val_actual   = trainer.validate(val_loader)
        test_loss,  test_r2,  test_pred,  test_actual  = trainer.validate(test_loader)

        train_rmse = np.sqrt(mean_squared_error(train_actual, train_pred))
        val_rmse   = np.sqrt(mean_squared_error(val_actual,   val_pred))
        test_rmse  = np.sqrt(mean_squared_error(test_actual,  test_pred))

        logging.info("\n" + "="*60)
        logging.info("Final Performance Metrics:")
        logging.info("="*60)
        logging.info(f"Test       - R²: {test_r2:.4f}, RMSE: {test_rmse:.2f}")
        logging.info(f"Validation - R²: {val_r2:.4f}, RMSE: {val_rmse:.2f}")
        logging.info(f"Training   - R²: {train_r2:.4f}, RMSE: {train_rmse:.2f}")
        logging.info(f"Best epoch: {checkpoint['epoch']}")

        pd.DataFrame({
            'Metric': ['Test_R2','Test_RMSE','Val_R2','Val_RMSE','Train_R2','Train_RMSE','Best_Epoch'],
            'Value':  [test_r2, test_rmse, val_r2, val_rmse, train_r2, train_rmse, checkpoint['epoch']]
        }).to_csv('results/performance_metrics.csv', index=False)

        pd.DataFrame(history).to_csv('results/training_history.csv', index=False)

        pd.concat([
            pd.DataFrame({'actual': train_actual, 'predicted': train_pred, 'dataset': 'train'}),
            pd.DataFrame({'actual': val_actual,   'predicted': val_pred,   'dataset': 'validation'}),
            pd.DataFrame({'actual': test_actual,  'predicted': test_pred,  'dataset': 'test'})
        ]).to_csv('results/predictions.csv', index=False)

        logging.info("\nResults saved to results/ directory")

    except Exception as e:
        logging.error(f"Error: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    main()