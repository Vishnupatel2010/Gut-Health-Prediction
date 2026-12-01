import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionPooling(nn.Module):
    """Attention-based pooling layer to aggregate token representations and yield attention scores."""
    def __init__(self, d_model: int):
        super().__init__()
        self.query = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor):
        # x: (Batch, Seq_len, d_model)
        attn_scores = self.query(torch.tanh(x)) # (Batch, Seq_len, 1)
        attn_weights = F.softmax(attn_scores, dim=1) # (Batch, Seq_len, 1)
        pooled = torch.sum(x * attn_weights, dim=1) # (Batch, d_model)
        return pooled, attn_weights.squeeze(-1) # (Batch, d_model), (Batch, Seq_len)

class MicrobiomeBranch(nn.Module):
    """
    Branch A: Microbiome Branch
    1D CNN -> Transformer Encoder -> Attention Pooling -> Microbiome Embedding
    """
    def __init__(self, in_features: int = 116, d_model: int = 64, n_heads: int = 4, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        # 1. 1D CNN: Extract local microbial patterns
        # in_channels=1, input shape: (Batch, 1, in_features)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2) # Length becomes in_features // 2 (116 // 2 = 58)

        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2) # Length becomes 58 // 2 = 29

        # Project CNN features to Transformer d_model
        # Output of pool2 is (Batch, 64, 29). We transpose to (Batch, 29, 64)
        self.proj = nn.Linear(64, d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, 29, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

        # 2. Transformer Encoder: Learn inter-microbial genus and diversity relationships
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 3. Attention Pooling: Aggregate to 64-dim microbiome embedding
        self.attn_pooling = AttentionPooling(d_model)

    def forward(self, x: torch.Tensor):
        # x: (Batch, in_features)
        x_cnn = x.unsqueeze(1) # (Batch, 1, 116)
        c1 = F.relu(self.bn1(self.conv1(x_cnn))) # (Batch, 32, 116)
        p1 = self.pool1(c1) # (Batch, 32, 58)
        c2 = F.relu(self.bn2(self.conv2(p1))) # (Batch, 64, 58)
        p2 = self.pool2(c2) # (Batch, 64, 29)

        # Transpose for transformer: (Batch, Seq_len=29, Channels=64)
        tokens = p2.transpose(1, 2)
        tokens = self.proj(tokens) + self.pos_embedding # (Batch, 29, d_model)
        tokens = self.dropout(tokens)

        # Transformer encoding
        trans_out = self.transformer_encoder(tokens) # (Batch, 29, d_model)

        # Attention pooling
        m_emb, attn_weights = self.attn_pooling(trans_out) # (Batch, d_model), (Batch, 29)
        return m_emb, attn_weights

class PersonalHealthBranch(nn.Module):
    """
    Branch B: Personal Health, Diet and Lifestyle Branch
    Dense Layers / MLP -> ReLU -> Dropout -> Health Embedding (dim: 64)
    """
    def __init__(self, in_features: int = 149, out_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor):
        # x: (Batch, in_features)
        h_emb = self.mlp(x) # (Batch, out_dim=64)
        return h_emb

class GutHealthCNNTransformer(nn.Module):
    """
    Proposed Hybrid CNN–Transformer Multi-Modal Multi-Task Architecture
    - Branch A: 1D CNN + Transformer Encoder + Attention Pooling (Microbiome)
    - Branch B: MLP (Personal Health + Diet + Lifestyle)
    - Feature Fusion: Concatenation (64 + 64 = 128)
    - Shared Dense Representation (64)
    - Head 1: Bowel Movement Quality (3 classes, Softmax)
    - Head 2: IBS Prediction (Binary, Sigmoid)
    - Head 3: IBD Prediction (Binary, Sigmoid)
    """
    def __init__(self, micro_dim: int = 116, health_dim: int = 149,
                 emb_dim: int = 64, n_heads: int = 4, num_transformer_layers: int = 2,
                 dropout: float = 0.25):
        super().__init__()
        
        # Two parallel branches
        self.micro_branch = MicrobiomeBranch(
            in_features=micro_dim, d_model=emb_dim, n_heads=n_heads,
            num_layers=num_transformer_layers, dropout=dropout
        )
        self.health_branch = PersonalHealthBranch(
            in_features=health_dim, out_dim=emb_dim, dropout=dropout
        )

        # Shared Dense Layers after Concatenation (64 + 64 = 128)
        self.shared_layers = nn.Sequential(
            nn.Linear(emb_dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU()
        )

        # Three Multi-Task Classification Heads
        # Head 1: Bowel Movement Quality (Normal=0, Constipated=1, Diarrhea=2)
        self.head_bmq = nn.Linear(emb_dim, 3)

        # Head 2: IBS Prediction (Binary: Negative / Positive)
        self.head_ibs = nn.Linear(emb_dim, 1)

        # Head 3: IBD Prediction (Binary: Negative / Positive)
        self.head_ibd = nn.Linear(emb_dim, 1)

    def forward(self, x_micro: torch.Tensor, x_health: torch.Tensor):
        # Branch A
        m_emb, attn_weights = self.micro_branch(x_micro) # (Batch, 64), (Batch, 29)

        # Branch B
        h_emb = self.health_branch(x_health) # (Batch, 64)

        # Feature Fusion (Concatenation)
        fused = torch.cat([m_emb, h_emb], dim=1) # (Batch, 128)

        # Shared Latent Representation
        shared_rep = self.shared_layers(fused) # (Batch, 64)

        # Heads (return raw logits for numerical stability with PyTorch loss functions)
        logits_bmq = self.head_bmq(shared_rep) # (Batch, 3)
        logits_ibs = self.head_ibs(shared_rep).squeeze(-1) # (Batch,)
        logits_ibd = self.head_ibd(shared_rep).squeeze(-1) # (Batch,)

        # Probabilities
        probs_bmq = F.softmax(logits_bmq, dim=-1)
        probs_ibs = torch.sigmoid(logits_ibs)
        probs_ibd = torch.sigmoid(logits_ibd)

        return {
            'logits_bmq': logits_bmq, 'probs_bmq': probs_bmq,
            'logits_ibs': logits_ibs, 'probs_ibs': probs_ibs,
            'logits_ibd': logits_ibd, 'probs_ibd': probs_ibd,
            'm_emb': m_emb, 'h_emb': h_emb, 'shared_rep': shared_rep,
            'attn_weights': attn_weights
        }
