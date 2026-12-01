import os
import sys
import json
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure root is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.cnn_transformer import GutHealthCNNTransformer
from models.loss import MaskedMultiTaskLoss

def train_model(bundle_path: str, models_dir: str, viz_dir: str,
                epochs: int = 80, batch_size: int = 32, lr: float = 0.0005, patience: int = 15):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")

    # Load preprocessed bundle
    bundle = joblib.load(bundle_path)
    train_data = bundle['train']
    val_data = bundle['val']
    meta = bundle['meta']

    # Convert to Tensors
    X_m_train = torch.tensor(train_data['X_micro'], dtype=torch.float32)
    X_h_train = torch.tensor(train_data['X_health'], dtype=torch.float32)
    y_bmq_train = torch.tensor(train_data['targets']['y_bmq'], dtype=torch.long)
    m_bmq_train = torch.tensor(train_data['targets']['mask_bmq'], dtype=torch.float32)
    y_ibs_train = torch.tensor(train_data['targets']['y_ibs'], dtype=torch.float32)
    m_ibs_train = torch.tensor(train_data['targets']['mask_ibs'], dtype=torch.float32)
    y_ibd_train = torch.tensor(train_data['targets']['y_ibd'], dtype=torch.float32)
    m_ibd_train = torch.tensor(train_data['targets']['mask_ibd'], dtype=torch.float32)

    X_m_val = torch.tensor(val_data['X_micro'], dtype=torch.float32).to(device)
    X_h_val = torch.tensor(val_data['X_health'], dtype=torch.float32).to(device)
    val_targets = {
        'y_bmq': torch.tensor(val_data['targets']['y_bmq'], dtype=torch.long).to(device),
        'mask_bmq': torch.tensor(val_data['targets']['mask_bmq'], dtype=torch.float32).to(device),
        'y_ibs': torch.tensor(val_data['targets']['y_ibs'], dtype=torch.float32).to(device),
        'mask_ibs': torch.tensor(val_data['targets']['mask_ibs'], dtype=torch.float32).to(device),
        'y_ibd': torch.tensor(val_data['targets']['y_ibd'], dtype=torch.float32).to(device),
        'mask_ibd': torch.tensor(val_data['targets']['mask_ibd'], dtype=torch.float32).to(device),
    }

    train_dataset = TensorDataset(
        X_m_train, X_h_train,
        y_bmq_train, m_bmq_train,
        y_ibs_train, m_ibs_train,
        y_ibd_train, m_ibd_train
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    model = GutHealthCNNTransformer(
        micro_dim=meta['micro_dim'],
        health_dim=meta['health_dim'],
        emb_dim=64,
        n_heads=4,
        num_transformer_layers=2,
        dropout=0.25
    ).to(device)

    # Loss function with class weights
    criterion = MaskedMultiTaskLoss(
        bmq_class_weights=meta['bmq_class_weights'],
        ibs_pos_weight=meta['ibs_pos_weight'],
        task_weights={'bmq': 1.0, 'ibs': 1.0, 'ibd': 0.5}
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {
        'train_loss': [], 'val_loss': [],
        'train_bmq_loss': [], 'val_bmq_loss': [],
        'train_ibs_loss': [], 'val_ibs_loss': []
    }

    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_model_path = os.path.join(models_dir, "best_multitask_model.pt")

    print(f"Beginning training for up to {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_bmq = 0.0
        total_ibs = 0.0
        n_batches = 0

        for xm_b, xh_b, y_bmq_b, m_bmq_b, y_ibs_b, m_ibs_b, y_ibd_b, m_ibd_b in train_loader:
            xm_b, xh_b = xm_b.to(device), xh_b.to(device)
            targets_b = {
                'y_bmq': y_bmq_b.to(device), 'mask_bmq': m_bmq_b.to(device),
                'y_ibs': y_ibs_b.to(device), 'mask_ibs': m_ibs_b.to(device),
                'y_ibd': y_ibd_b.to(device), 'mask_ibd': m_ibd_b.to(device)
            }

            optimizer.zero_grad()
            outputs = model(xm_b, xh_b)
            loss, loss_dict = criterion(outputs, targets_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_train_loss += loss_dict['loss_total']
            total_bmq += loss_dict['loss_bmq']
            total_ibs += loss_dict['loss_ibs']
            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(X_m_val, X_h_val)
            val_loss, val_loss_dict = criterion(val_out, val_targets)

        avg_train = total_train_loss / n_batches
        avg_val = val_loss_dict['loss_total']

        history['train_loss'].append(avg_train)
        history['val_loss'].append(avg_val)
        history['train_bmq_loss'].append(total_bmq / n_batches)
        history['val_bmq_loss'].append(val_loss_dict['loss_bmq'])
        history['train_ibs_loss'].append(total_ibs / n_batches)
        history['val_ibs_loss'].append(val_loss_dict['loss_ibs'])

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs}] - Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} (BMQ: {val_loss_dict['loss_bmq']:.4f}, IBS: {val_loss_dict['loss_ibs']:.4f})")

        # Early Stopping check
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'meta': meta
            }, best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}. Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}.")
                break

    print(f"Training completed. Best model saved to {best_model_path}")

    # Plot Training & Validation Loss curves
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Training Total Loss', color='#2980b9', lw=2)
    plt.plot(history['val_loss'], label='Validation Total Loss', color='#e74c3c', lw=2)
    plt.axvline(best_epoch - 1, color='green', linestyle='--', label=f'Best Epoch ({best_epoch})')
    plt.title("Hybrid CNN–Transformer Multi-Task Training Curves", fontweight='bold')
    plt.xlabel("Epoch")
    plt.ylabel("Masked Multi-Task Loss")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    loss_curve_path = os.path.join(viz_dir, "training_validation_loss.png")
    plt.savefig(loss_curve_path, dpi=200)
    plt.close()
    print(f"Saved loss curve figure to: {loss_curve_path}")

    # Save history json
    with open(os.path.join(models_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    return best_model_path, history

if __name__ == '__main__':
    bundle_f = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\data\processed\processed_tensors_bundle.joblib"
    m_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\saved_models"
    v_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\visualizations\training"
    train_model(bundle_f, m_dir, v_dir, epochs=80, batch_size=32, lr=0.0005, patience=15)
