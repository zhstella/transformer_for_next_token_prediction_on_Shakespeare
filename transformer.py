"""
Assignment 3: Transformer is All You Need
Tiny Transformer for Next-Token Prediction on Shakespeare Corpus
"""

import os
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, save only
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

# ============================================================
# 0. Reproducibility
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ============================================================
# 1. Data Preparation
# ============================================================

# --- 1a. Load Tiny Shakespeare ---
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def download_data(url, filepath="input.txt"):
    if not os.path.exists(filepath):
        import urllib.request
        print("Downloading Tiny Shakespeare dataset...")
        urllib.request.urlretrieve(url, filepath)
    with open(filepath, "r") as f:
        text = f.read()
    print(f"Loaded {len(text)} characters")
    return text

text = download_data(DATA_URL)

# --- 1b. Tokenization (BPE, vocab ≤ 500) ---
VOCAB_SIZE = 500

def train_bpe_tokenizer(text, vocab_size, save_path="bpe_tokenizer.json"):
    """Train a BPE tokenizer on the text with the given vocab size."""
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>", "<pad>"],
        min_frequency=2,
    )

    # Train from text directly by writing to a temp file
    tmp_path = "_tmp_train.txt"
    with open(tmp_path, "w") as f:
        f.write(text)
    tokenizer.train([tmp_path], trainer)
    os.remove(tmp_path)

    tokenizer.save(save_path)
    print(f"Trained BPE tokenizer with vocab size: {tokenizer.get_vocab_size()}")
    return tokenizer

tokenizer = train_bpe_tokenizer(text, VOCAB_SIZE)
actual_vocab_size = tokenizer.get_vocab_size()
print(f"Actual vocabulary size: {actual_vocab_size}")

# Encode the full text
encoded = tokenizer.encode(text)
tokens = encoded.ids
print(f"Total tokens: {len(tokens)}")

# --- 1c. Sequence Formatting ---
SEQ_LEN = 50  # context length

class ShakespeareDataset(Dataset):
    """Creates overlapping sequences for next-token prediction."""
    def __init__(self, token_ids, seq_len):
        self.seq_len = seq_len
        self.token_ids = token_ids
        # Number of sequences: overlapping with stride 1
        # But stride-1 creates too many samples; use stride = seq_len // 2 for overlap
        self.stride = seq_len // 2
        self.num_sequences = max(0, (len(token_ids) - seq_len) // self.stride)

    def __len__(self):
        return self.num_sequences

    def __getitem__(self, idx):
        start = idx * self.stride
        end = start + self.seq_len + 1  # +1 for the target shift
        chunk = self.token_ids[start:end]
        x = torch.tensor(chunk[:-1], dtype=torch.long)   # input: first N tokens
        y = torch.tensor(chunk[1:], dtype=torch.long)     # target: shifted by 1
        return x, y

# --- 1d. Data Split (80/20) ---
split_idx = int(len(tokens) * 0.8)
train_tokens = tokens[:split_idx]
val_tokens = tokens[split_idx:]

train_dataset = ShakespeareDataset(train_tokens, SEQ_LEN)
val_dataset = ShakespeareDataset(val_tokens, SEQ_LEN)

print(f"Train sequences: {len(train_dataset)}, Val sequences: {len(val_dataset)}")

BATCH_SIZE = 64
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=True)

# ============================================================
# 2. Tiny Transformer Implementation
# ============================================================

# --- 2a. Rotary Positional Embedding (RoPE) ---
class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE) from Su et al., 2021.
    Encodes position by rotating pairs of dimensions in Q and K,
    so that the dot product naturally depends on relative position.
    """
    def __init__(self, head_dim, max_len=512, base=10000.0):
        super().__init__()
        # Compute inverse frequencies for each pair of dimensions
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

        # Precompute sin/cos for all positions
        self._build_cache(max_len)

    def _build_cache(self, max_len):
        pos = torch.arange(max_len, dtype=torch.float)
        freqs = torch.outer(pos, self.inv_freq)  # (max_len, head_dim//2)
        # Duplicate for pairing: [cos, cos, ...], [sin, sin, ...]
        cos_cached = freqs.cos()  # (max_len, head_dim//2)
        sin_cached = freqs.sin()  # (max_len, head_dim//2)
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)

    def forward(self, q, k):
        """
        Apply RoPE to query and key tensors.
        q, k: (B, n_heads, T, head_dim)
        """
        T = q.size(2)
        cos = self.cos_cached[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim//2)
        sin = self.sin_cached[:T].unsqueeze(0).unsqueeze(0)

        q_rot = self._apply_rotary(q, cos, sin)
        k_rot = self._apply_rotary(k, cos, sin)
        return q_rot, k_rot

    @staticmethod
    def _apply_rotary(x, cos, sin):
        """Rotate pairs of dimensions: (x0, x1) -> (x0*cos - x1*sin, x0*sin + x1*cos)."""
        # Split into even/odd pairs
        x_even = x[..., 0::2]  # (B, n_heads, T, head_dim//2)
        x_odd = x[..., 1::2]
        # Apply rotation
        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd = x_even * sin + x_odd * cos
        # Interleave back: stack along last dim then reshape
        x_rot = torch.stack([x_rot_even, x_rot_odd], dim=-1)  # (..., head_dim//2, 2)
        return x_rot.flatten(-2)  # (..., head_dim)


# --- 2b. RMSNorm ---
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x / rms)


# --- 2c. Multi-Head Self-Attention with Causal Mask and RoPE ---
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len=512, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_len=max_seq_len)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.attn_weights = None  # store for visualization

    def forward(self, x):
        B, T, C = x.shape

        # Project to Q, K, V
        qkv = self.qkv_proj(x)  # (B, T, 3*C)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, T, C)

        # Reshape for multi-head: (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K (positional info injected here)
        q, k = self.rope(q, k)

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale  # (B, n_heads, T, T)

        # Causal mask: prevent attending to future tokens
        causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        attn_scores = attn_scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_probs = F.softmax(attn_scores, dim=-1)
        self.attn_weights = attn_probs.detach()  # save for visualization
        attn_probs = self.attn_drop(attn_probs)

        # Weighted sum
        out = torch.matmul(attn_probs, v)  # (B, n_heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.out_proj(out))


# --- 2d. Feed-Forward Network ---
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# --- 2e. Transformer Block ---
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, max_seq_len=512, dropout=0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, max_seq_len, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):
        # Pre-norm architecture with residual connections
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


# --- 2f. Tiny Transformer Language Model ---
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_seq_len, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.emb_drop = nn.Dropout(dropout)
        # Positional info is injected via RoPE inside each attention layer
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, max_seq_len, dropout) for _ in range(n_layers)
        ])
        self.norm_final = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Weight tying
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        # x: (B, T) token indices
        x = self.emb_drop(self.token_emb(x))
        for block in self.blocks:
            x = block(x)
        x = self.norm_final(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits

    def get_attention_weights(self):
        """Return attention weights from all layers."""
        return [block.attn.attn_weights for block in self.blocks]


# ============================================================
# 3. Training
# ============================================================

# Hyperparameters
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
D_FF = 256
MAX_SEQ_LEN = SEQ_LEN
LR = 1e-3
EPOCHS = 10
DROPOUT = 0.1

model = TinyTransformer(actual_vocab_size, D_MODEL, N_HEADS, N_LAYERS, D_FF, MAX_SEQ_LEN, DROPOUT).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

num_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parameters: {num_params:,}")
print(f"Architecture: {N_LAYERS} layers, {N_HEADS} heads, d_model={D_MODEL}, d_ff={D_FF}")
print(f"Sequence length: {SEQ_LEN}, Vocab size: {actual_vocab_size}")
print(f"Training for {EPOCHS} epochs with lr={LR}\n")


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    num_batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)  # (B, T, V)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
    return total_loss / num_batches


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    num_batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += loss.item()
        num_batches += 1
    return total_loss / num_batches


# Training loop
train_losses = []
val_losses = []

print("=" * 60)
print(f"{'Epoch':>5} | {'Train Loss':>11} | {'Val Loss':>11} | {'Val PPL':>10}")
print("-" * 60)

for epoch in range(1, EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, optimizer, DEVICE)
    val_loss = evaluate(model, val_loader, DEVICE)
    scheduler.step()

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    val_ppl = math.exp(val_loss)
    print(f"{epoch:5d} | {train_loss:11.4f} | {val_loss:11.4f} | {val_ppl:10.2f}")

print("=" * 60)
final_ppl = math.exp(val_losses[-1])
print(f"\nFinal Validation Perplexity (PPL): {final_ppl:.2f}")

# ============================================================
# 4. Visualization
# ============================================================
os.makedirs("figures", exist_ok=True)

# --- 4a. Loss Curves ---
plt.figure(figsize=(8, 5))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train Loss", marker="o", markersize=4)
plt.plot(range(1, EPOCHS + 1), val_losses, label="Val Loss", marker="s", markersize=4)
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/loss_curves.png", dpi=150)
plt.close()
print("Saved: figures/loss_curves.png")

# --- 4b. Attention Heatmaps ---
@torch.no_grad()
def visualize_attention(model, tokenizer, text_prompt, device, max_tokens=30):
    """Visualize attention heatmaps for a given text prompt."""
    model.eval()
    encoded = tokenizer.encode(text_prompt)
    input_ids = encoded.ids[:max_tokens]
    # Get readable token labels: decode each token individually
    token_labels = [tokenizer.decode([tid]).replace("\n", "\\n") for tid in input_ids]

    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    _ = model(x)
    attn_weights = model.get_attention_weights()

    n_layers = len(attn_weights)
    n_heads = attn_weights[0].shape[1]

    fig, axes = plt.subplots(n_layers, n_heads, figsize=(4 * n_heads, 4 * n_layers))
    if n_layers == 1:
        axes = axes[np.newaxis, :]
    if n_heads == 1:
        axes = axes[:, np.newaxis]

    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            ax = axes[layer_idx, head_idx]
            attn = attn_weights[layer_idx][0, head_idx].cpu().numpy()
            T = len(input_ids)
            attn = attn[:T, :T]

            im = ax.imshow(attn, cmap="Blues", vmin=0, vmax=attn.max())
            ax.set_title(f"Layer {layer_idx+1}, Head {head_idx+1}", fontsize=10)

            if T <= 20:
                ax.set_xticks(range(T))
                ax.set_yticks(range(T))
                ax.set_xticklabels(token_labels, rotation=90, fontsize=6)
                ax.set_yticklabels(token_labels, fontsize=6)
            else:
                ax.set_xlabel("Key Position", fontsize=8)
                ax.set_ylabel("Query Position", fontsize=8)

            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Attention Heatmaps", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("figures/attention_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: figures/attention_heatmaps.png")

# Visualize with a sample
sample_text = "ROMEO:\nO, she doth teach the torches to burn bright!"
visualize_attention(model, tokenizer, sample_text, DEVICE)

# --- 4c. Attention evolution: save attention at different stages ---
# We'll show attention for the same prompt comparing early vs final
# (already have final; for the report, one could save checkpoints during training)

# --- 4d. Perplexity bar chart ---
plt.figure(figsize=(8, 5))
ppls = [math.exp(l) for l in val_losses]
plt.plot(range(1, EPOCHS + 1), ppls, marker="o", color="coral", markersize=4)
plt.xlabel("Epoch")
plt.ylabel("Perplexity (PPL)")
plt.title("Validation Perplexity over Epochs")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figures/perplexity_curve.png", dpi=150)
plt.close()
print("Saved: figures/perplexity_curve.png")


# ============================================================
# 5. Text Generation (Optional but recommended)
# ============================================================

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100, temperature=0.8, top_k=40, device="cpu"):
    """Generate text autoregressively from a prompt."""
    model.eval()
    encoded = tokenizer.encode(prompt)
    input_ids = encoded.ids

    generated = list(input_ids)

    for _ in range(max_new_tokens):
        # Use only the last SEQ_LEN tokens as context
        context = generated[-SEQ_LEN:]
        x = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(x)
        next_logits = logits[0, -1, :] / temperature

        # Top-k sampling
        if top_k > 0:
            topk_vals, topk_idx = torch.topk(next_logits, top_k)
            next_logits = torch.full_like(next_logits, float("-inf"))
            next_logits.scatter_(0, topk_idx, topk_vals)

        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1).item()
        generated.append(next_token)

    return tokenizer.decode(generated)


print("\n" + "=" * 60)
print("Sample Generations")
print("=" * 60)

prompts = [
    "ROMEO:\n",
    "To be or not to be",
    "The king shall",
]

for prompt in prompts:
    print(f"\n--- Prompt: {repr(prompt)} ---")
    output = generate(model, tokenizer, prompt, max_new_tokens=80, temperature=0.8, device=DEVICE)
    print(output)
    print()

# ============================================================
# 6. Attention Evolution Visualization
# ============================================================
# Retrain briefly to capture attention at different stages

@torch.no_grad()
def capture_attention_snapshot(model, tokenizer, text_prompt, device, max_tokens=20):
    """Capture attention weights for a prompt."""
    model.eval()
    encoded = tokenizer.encode(text_prompt)
    input_ids = encoded.ids[:max_tokens]
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    _ = model(x)
    return model.get_attention_weights()


def plot_attention_evolution(snapshots, labels, save_path="figures/attention_evolution.png"):
    """Plot attention maps at different training stages side by side."""
    n_stages = len(snapshots)
    fig, axes = plt.subplots(1, n_stages, figsize=(5 * n_stages, 4))
    if n_stages == 1:
        axes = [axes]

    for i, (attn_list, label) in enumerate(zip(snapshots, labels)):
        # Show Layer 1, Head 1
        attn = attn_list[0][0, 0].cpu().numpy()
        T = attn.shape[0]
        axes[i].imshow(attn[:T, :T], cmap="Blues", vmin=0)
        axes[i].set_title(f"{label}\n(Layer 1, Head 1)", fontsize=11)
        axes[i].set_xlabel("Key Position")
        axes[i].set_ylabel("Query Position")

    plt.suptitle("Attention Evolution During Training", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# Re-initialize model for evolution visualization
print("\n--- Training small model for attention evolution visualization ---")
evo_model = TinyTransformer(actual_vocab_size, D_MODEL, N_HEADS, N_LAYERS, D_FF, MAX_SEQ_LEN, DROPOUT).to(DEVICE)
evo_optimizer = torch.optim.AdamW(evo_model.parameters(), lr=LR, weight_decay=0.01)

evo_prompt = "ROMEO:\nO, she doth teach"
snapshots = []
snapshot_labels = []

# Before training
snap = capture_attention_snapshot(evo_model, tokenizer, evo_prompt, DEVICE)
snapshots.append(snap)
snapshot_labels.append("Epoch 0\n(Random Init)")

# Train a few epochs and capture
evo_checkpoints = [1, 3, 6, 10]
for epoch in range(1, max(evo_checkpoints) + 1):
    train_one_epoch(evo_model, train_loader, evo_optimizer, DEVICE)
    if epoch in evo_checkpoints:
        snap = capture_attention_snapshot(evo_model, tokenizer, evo_prompt, DEVICE)
        snapshots.append(snap)
        snapshot_labels.append(f"Epoch {epoch}")

plot_attention_evolution(snapshots, snapshot_labels)

# ============================================================
# 7. Summary
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Vocabulary size:        {actual_vocab_size}")
print(f"  Sequence length:        {SEQ_LEN}")
print(f"  Model parameters:       {num_params:,}")
print(f"  Architecture:           {N_LAYERS} layers, {N_HEADS} heads")
print(f"  d_model={D_MODEL}, d_ff={D_FF}")
print(f"  Final Train Loss:       {train_losses[-1]:.4f}")
print(f"  Final Val Loss:         {val_losses[-1]:.4f}")
print(f"  Final Val Perplexity:   {final_ppl:.2f}")
print(f"  Figures saved in:       figures/")
print("=" * 60)
