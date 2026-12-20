"""
OPAL Opponent Behaviour Model
=============================
Trains a sequence model to predict opponent actions from parsed replay trajectories.
Uses Metamon's ParsedReplayDataset (tokenized observations).
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
import numpy as np
from tqdm import tqdm

# Add jg-metamon to path
METAMON_PATH = Path(__file__).parent / "jg-metamon"
if METAMON_PATH.exists():
    sys.path.insert(0, str(METAMON_PATH))

try:
    from metamon.data import ParsedReplayDataset
    from metamon.interface import (
        DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward,
        TokenizedObservationSpace
    )
    from metamon.tokenizer import get_tokenizer
except ImportError as e:
    print(f"❌ Failed to import metamon: {e}")
    print("Install it first: cd jg-metamon && pip install -e .")
    sys.exit(1)


# ============================================================
# 1. DATASET WRAPPER — converts Metamon dataset to opponent-model format
# ============================================================

class OpponentModelDataset(Dataset):
    """
    Wraps ParsedReplayDataset to yield (obs, opponent_action, legal_mask) per timestep.
    Filters out missing/unrecoverable actions.
    """
    def __init__(
        self,
        metamon_dataset: ParsedReplayDataset,
        max_seq_len: int = 256,
        min_seq_len: int = 10,
    ):
        self.metamon_dataset = metamon_dataset
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.valid_indices = self._filter_valid_battles()
        print(f"✅ OpponentModelDataset: {len(self.valid_indices)} valid battles (from {len(metamon_dataset)} total)")

    def _filter_valid_battles(self) -> List[int]:
        """Keep battles with enough non-missing opponent actions."""
        valid = []
        for idx in range(len(self.metamon_dataset)):
            try:
                obs_dict, action_dict, rewards, dones = self.metamon_dataset[idx]
                missing = action_dict["missing"]  # [seq_len] bool
                chosen = action_dict["chosen"]    # [seq_len] int
                legal = action_dict["legal"]      # [seq_len] Set[int]

                # Count non-missing opponent actions
                valid_steps = sum(1 for m, c in zip(missing, chosen) if not m and c >= 0)
                if valid_steps >= self.min_seq_len:
                    valid.append(idx)
            except Exception:
                continue
        return valid

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> Dict:
        real_idx = self.valid_indices[idx]
        obs_dict, action_dict, rewards, dones = self.metamon_dataset[real_idx]

        seq_len = len(action_dict["chosen"])
        seq_len = min(seq_len, self.max_seq_len)

        # --- Observations ---
        # obs_dict has "text" (List[str]) and "numerical" (List[np.ndarray])
        text_obs = obs_dict["text"][:seq_len]
        num_obs = obs_dict["numerical"][:seq_len]  # List[np.ndarray]

        # --- Targets: opponent actions ---
        opponent_actions = action_dict["chosen"][:seq_len]      # List[int]
        legal_actions = action_dict["legal"][:seq_len]          # List[Set[int]]
        missing = action_dict["missing"][:seq_len]              # List[bool]

        # Build legal mask tensor [seq_len, action_dim]
        action_dim = self.metamon_dataset.action_space.n
        legal_mask = torch.zeros(seq_len, action_dim, dtype=torch.bool)
        for t, legal_set in enumerate(legal_actions):
            for a in legal_set:
                if 0 <= a < action_dim:
                    legal_mask[t, a] = True

        # Mask for valid (non-missing) timesteps
        valid_mask = torch.tensor([not m for m in missing], dtype=torch.bool)

        return {
            "text": text_obs,                    # List[str] length seq_len
            "numerical": num_obs,                # List[np.ndarray] length seq_len
            "opponent_actions": torch.tensor(opponent_actions, dtype=torch.long),  # [seq_len]
            "legal_mask": legal_mask,            # [seq_len, action_dim]
            "valid_mask": valid_mask,            # [seq_len] bool
            "seq_len": seq_len,
        }


def collate_opponent_batch(batch: List[Dict]) -> Dict:
    """Pads variable-length sequences in a batch."""
    max_len = max(item["seq_len"] for item in batch)
    batch_size = len(batch)

    # Get dimensions from first item
    num_dim = batch[0]["numerical"][0].shape[0] if batch[0]["numerical"] else 0
    action_dim = batch[0]["legal_mask"].shape[1]

    # Padded tensors
    padded_numerical = torch.zeros(batch_size, max_len, num_dim, dtype=torch.float32)
    padded_opponent_actions = torch.full((batch_size, max_len), -1, dtype=torch.long)
    padded_legal_mask = torch.zeros(batch_size, max_len, action_dim, dtype=torch.bool)
    padded_valid_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    text_batch = []

    for i, item in enumerate(batch):
        seq_len = item["seq_len"]
        # Numerical observations
        if seq_len > 0:
            padded_numerical[i, :seq_len] = torch.tensor(np.stack(item["numerical"]), dtype=torch.float32)
        # Opponent actions
        padded_opponent_actions[i, :seq_len] = item["opponent_actions"]
        # Legal mask
        padded_legal_mask[i, :seq_len] = item["legal_mask"]
        # Valid mask (non-missing)
        padded_valid_mask[i, :seq_len] = item["valid_mask"]
        # Attention mask (for transformer)
        attention_mask[i, :seq_len] = True
        # Text (keep as list of lists for tokenization later if needed)
        text_batch.append(item["text"])

    return {
        "numerical": padded_numerical,              # [B, T, num_dim]
        "opponent_actions": padded_opponent_actions, # [B, T]
        "legal_mask": padded_legal_mask,            # [B, T, action_dim]
        "valid_mask": padded_valid_mask,            # [B, T]
        "attention_mask": attention_mask,           # [B, T]
        "text": text_batch,                         # List[List[str]]
    }


# ============================================================
# 2. MODEL — Causal Transformer for action prediction
# ============================================================

class OpponentTransformer(nn.Module):
    """
    Causal Transformer that predicts opponent's next action given battle history.
    Input: numerical observations [B, T, num_dim]
    Output: action logits [B, T, action_dim]
    """
    def __init__(
        self,
        num_dim: int,
        action_dim: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.num_dim = num_dim
        self.action_dim = action_dim
        self.d_model = d_model

        # Input projection
        self.input_proj = nn.Linear(num_dim, d_model)

        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(max_seq_len, d_model) * 0.02)

        # Transformer encoder (causal)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Output head
        self.action_head = nn.Linear(d_model, action_dim)

        # Causal mask buffer
        self.register_buffer("causal_mask", self._generate_causal_mask(max_seq_len))

    def _generate_causal_mask(self, size: int) -> torch.Tensor:
        """Upper-triangular mask for causal attention."""
        mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
        return mask

    def forward(
        self,
        numerical: torch.Tensor,           # [B, T, num_dim]
        attention_mask: torch.Tensor,      # [B, T] bool (True = valid)
    ) -> torch.Tensor:                     # [B, T, action_dim]
        B, T, _ = numerical.shape
        device = numerical.device

        # Project input
        x = self.input_proj(numerical)                    # [B, T, d_model]
        x = x + self.pos_encoding[:T].unsqueeze(0)        # Add positional encoding

        # Causal mask for this sequence length
        causal_mask = self.causal_mask[:T, :T].to(device)  # [T, T]

        # Key padding mask: True = ignore (pad positions)
        key_padding_mask = ~attention_mask                 # [B, T]

        # Transformer
        x = self.transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )  # [B, T, d_model]

        # Action logits
        logits = self.action_head(x)                       # [B, T, action_dim]
        return logits


# ============================================================
# 3. LOSS — Masked cross-entropy with legal-action masking
# ============================================================

def opponent_loss(
    logits: torch.Tensor,           # [B, T, action_dim]
    targets: torch.Tensor,          # [B, T] (opponent actions, -1 for pad)
    legal_mask: torch.Tensor,       # [B, T, action_dim] bool
    valid_mask: torch.Tensor,       # [B, T] bool (non-missing)
) -> Tuple[torch.Tensor, Dict]:
    """
    Computes cross-entropy only on valid timesteps, masking illegal actions.
    """
    B, T, A = logits.shape

    # Flatten
    logits_flat = logits.view(-1, A)           # [B*T, A]
    targets_flat = targets.view(-1)            # [B*T]
    legal_flat = legal_mask.view(-1, A)        # [B*T, A]
    valid_flat = valid_mask.view(-1)           # [B*T]

    # Valid positions: not padding AND not missing
    valid_positions = valid_flat & (targets_flat >= 0)

    if valid_positions.sum() == 0:
        return torch.tensor(0.0, device=logits.device, requires_grad=True), {"loss": 0.0, "valid_tokens": 0}

    # Mask illegal actions with -inf before softmax
    logits_masked = logits_flat.masked_fill(~legal_flat, float('-inf'))

    # Cross-entropy on valid positions only
    loss = F.cross_entropy(
        logits_masked[valid_positions],
        targets_flat[valid_positions],
        reduction="mean",
    )

    # Accuracy on valid positions
    with torch.no_grad():
        preds = logits_masked.argmax(dim=-1)
        correct = (preds[valid_positions] == targets_flat[valid_positions]).float().mean().item()

    return loss, {
        "loss": loss.item(),
        "accuracy": correct,
        "valid_tokens": valid_positions.sum().item(),
    }


# ============================================================
# 4. TRAINING / EVALUATION LOOPS
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler=None,
    grad_clip: float = 1.0,
) -> Dict:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_tokens = 0
    num_batches = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        numerical = batch["numerical"].to(device)
        targets = batch["opponent_actions"].to(device)
        legal_mask = batch["legal_mask"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        optimizer.zero_grad()
        logits = model(numerical, attention_mask)
        loss, metrics = opponent_loss(logits, targets, legal_mask, valid_mask)

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler:
            scheduler.step()

        total_loss += metrics["loss"] * metrics["valid_tokens"]
        total_acc += metrics["accuracy"] * metrics["valid_tokens"]
        total_tokens += metrics["valid_tokens"]
        num_batches += 1

        pbar.set_postfix({"loss": f"{metrics['loss']:.4f}", "acc": f"{metrics['accuracy']:.3f}"})

    return {
        "loss": total_loss / max(total_tokens, 1),
        "accuracy": total_acc / max(total_tokens, 1),
        "tokens": total_tokens,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_tokens = 0

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        numerical = batch["numerical"].to(device)
        targets = batch["opponent_actions"].to(device)
        legal_mask = batch["legal_mask"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        logits = model(numerical, attention_mask)
        loss, metrics = opponent_loss(logits, targets, legal_mask, valid_mask)

        total_loss += metrics["loss"] * metrics["valid_tokens"]
        total_acc += metrics["accuracy"] * metrics["valid_tokens"]
        total_tokens += metrics["valid_tokens"]

    return {
        "loss": total_loss / max(total_tokens, 1),
        "accuracy": total_acc / max(total_tokens, 1),
        "tokens": total_tokens,
    }


# ============================================================
# 5. MAIN — Setup, Train, Save
# ============================================================

def get_action_dim(dataset: ParsedReplayDataset) -> int:
    """Get action space size from Metamon dataset."""
    return dataset.action_space.n


def get_num_dim(dataset: ParsedReplayDataset) -> int:
    """Get numerical observation dimension."""
    sample = dataset[0]
    return sample[0]["numerical"][0].shape[0]


def build_dataloaders(
    format_name: str = "gen4ou",
    version: str = "v4",
    max_seq_len: int = 256,
    min_rating: int = 1300,
    batch_size: int = 32,
    num_workers: int = 4,
    val_split: float = 0.1,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """Build train/val dataloaders for opponent modelling."""

    print(f"📥 Loading ParsedReplayDataset: {format_name} v{version}...")

    # Tokenized observations (fixed vocab, transformer-ready)
    tokenizer = get_tokenizer("DefaultObservationSpace-v0")  # Gen 1-4 vocab
    base_dataset = ParsedReplayDataset(
        observation_space=TokenizedObservationSpace(
            DefaultObservationSpace(),
            tokenizer=tokenizer,
        ),
        action_space=DefaultActionSpace(),
        reward_function=DefaultShapedReward(),
        formats=[format_name],
        max_seq_len=max_seq_len,
        min_rating=min_rating,
        shuffle=True,
    )

    print(f"📊 Raw ParsedReplayDataset: {len(base_dataset)} total battles")
    print(f"   Format: {format_name}, Version: {version}")
    print(f"   Max seq len: {max_seq_len}, Min rating: {min_rating}")
    print(f"   Action space size: {base_dataset.action_space.n}")

    # Wrap for opponent modelling
    opp_dataset = OpponentModelDataset(base_dataset, max_seq_len=max_seq_len)

    # Split by battle (not by timestep!) — already done by OpponentModelDataset
    val_size = int(len(opp_dataset) * val_split)
    train_size = len(opp_dataset) - val_size
    train_dataset, val_dataset = random_split(
        opp_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_opponent_batch, num_workers=num_workers,
        pin_memory=True, persistent_workers=num_workers > 0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_opponent_batch, num_workers=num_workers,
        pin_memory=True, persistent_workers=num_workers > 0
    )

    action_dim = get_action_dim(base_dataset)
    num_dim = get_num_dim(base_dataset)

    # === DETAILED DATASET STATISTICS ===
    print(f"\n{'='*60}")
    print(f"📊 DATASET SIZE SUMMARY")
    print(f"{'='*60}")
    print(f"Raw battles (ParsedReplayDataset):     {len(base_dataset):>10,}")
    print(f"Valid battles (OpponentModelDataset):  {len(opp_dataset):>10,}")
    print(f"  → Filtered out:                      {len(base_dataset) - len(opp_dataset):>10,} ({(1 - len(opp_dataset)/len(base_dataset))*100:.1f}%)")
    print(f"Train battles:                         {len(train_dataset):>10,}")
    print(f"Val battles:                           {len(val_dataset):>10,}")
    print(f"Train batches/epoch:                   {len(train_loader):>10,}")
    print(f"Val batches/epoch:                     {len(val_loader):>10,}")
    
    # Estimate total timesteps (sample a few battles)
    print(f"\n📈 ESTIMATED TIMESTEPS (per epoch):")
    sample_size = min(100, len(train_dataset))
    total_train_steps = 0
    total_valid_steps = 0
    for i in range(sample_size):
        item = train_dataset[i]
        seq_len = item["seq_len"]
        valid_steps = item["valid_mask"].sum().item()
        total_train_steps += seq_len
        total_valid_steps += valid_steps
    avg_seq_len = total_train_steps / sample_size
    avg_valid_steps = total_valid_steps / sample_size
    est_train_timesteps = avg_seq_len * len(train_dataset)
    est_valid_timesteps = avg_valid_steps * len(val_dataset)
    est_train_valid = avg_valid_steps * len(train_dataset)
    
    print(f"  Avg sequence length (sampled):       {avg_seq_len:>10.1f}")
    print(f"  Avg valid (non-missing) steps:       {avg_valid_steps:>10.1f}")
    print(f"  Est. train timesteps/epoch:          {est_train_timesteps:>10,.0f}")
    print(f"  Est. train VALID timesteps/epoch:    {est_train_valid:>10,.0f}")
    print(f"  Est. val timesteps/epoch:            {est_valid_timesteps:>10,.0f}")
    print(f"  Est. val VALID timesteps/epoch:      {avg_valid_steps * len(val_dataset):>10,.0f}")
    print(f"{'='*60}\n")

    print(f"📊 Obs dim: {num_dim}, Action dim: {action_dim}")

    return train_loader, val_loader, num_dim, action_dim


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict,
    config: Dict,
    path: Path,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": config,
    }, path)
    print(f"💾 Saved checkpoint: {path}")


def main():
    parser = argparse.ArgumentParser(description="OPAL Opponent Behaviour Model Training")
    parser.add_argument("--format", type=str, default="gen4ou", help="Battle format (gen4ou, gen9ou)")
    parser.add_argument("--version", type=str, default="v4", help="Parsed replay version")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--d-model", type=int, default=256, help="Transformer d_model")
    parser.add_argument("--n-layers", type=int, default=4, help="Transformer layers")
    parser.add_argument("--n-heads", type=int, default=8, help="Attention heads")
    parser.add_argument("--max-seq-len", type=int, default=256, help="Max sequence length")
    parser.add_argument("--min-rating", type=int, default=1300, help="Minimum player rating")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--device", type=str, default="auto", help="Device (cuda, cpu, auto)")
    parser.add_argument("--output-dir", type=str, default="opal_checkpoints/opponent_model", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate, don't train")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to load for eval/resume")

    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"🖥️  Device: {device}")

    # Seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Data
    train_loader, val_loader, num_dim, action_dim = build_dataloaders(
        format_name=args.format,
        version=args.version,
        max_seq_len=args.max_seq_len,
        min_rating=args.min_rating,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        seed=args.seed,
    )

    # Model
    model = OpponentTransformer(
        num_dim=num_dim,
        action_dim=action_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_model * 4,
        dropout=0.1,
        max_seq_len=args.max_seq_len,
    ).to(device)

    print(f"🧠 Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    # Load checkpoint if provided
    start_epoch = 0
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        print(f"📂 Loaded checkpoint from epoch {ckpt['epoch']}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    config = vars(args)
    config.update({"num_dim": num_dim, "action_dim": action_dim})
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    if args.eval_only:
        print("🔍 Evaluation only...")
        val_metrics = evaluate(model, val_loader, device)
        print(f"📊 Val Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} | Tokens: {val_metrics['tokens']}")
        return

    # Training loop
    print(f"🚀 Starting training for {args.epochs} epochs...")
    best_val_loss = float("inf")

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*50}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, device, scheduler)
        val_metrics = evaluate(model, val_loader, device)

        print(f"📈 Train: Loss={train_metrics['loss']:.4f} Acc={train_metrics['accuracy']:.4f}")
        print(f"📉 Val:   Loss={val_metrics['loss']:.4f} Acc={val_metrics['accuracy']:.4f}")

        # Save best
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                model, optimizer, epoch,
                {"train": train_metrics, "val": val_metrics},
                config,
                output_dir / "best_model.pt"
            )
            print(f"🏆 New best validation loss: {best_val_loss:.4f}")

        # Save latest
        save_checkpoint(
            model, optimizer, epoch,
            {"train": train_metrics, "val": val_metrics},
            config,
            output_dir / "latest_model.pt"
        )

    # === FINAL TRAINING SUMMARY ===
    total_train_batches = len(train_loader) * (epoch + 1 - start_epoch)
    # Recompute estimates for final summary
    sample_size = min(100, len(train_loader.dataset))
    total_train_steps = 0
    total_valid_steps = 0
    for i in range(sample_size):
        item = train_loader.dataset[i]
        seq_len = item["seq_len"]
        valid_steps = item["valid_mask"].sum().item()
        total_train_steps += seq_len
        total_valid_steps += valid_steps
    avg_seq_len = total_train_steps / sample_size if sample_size > 0 else 0
    avg_valid_steps = total_valid_steps / sample_size if sample_size > 0 else 0
    est_train_valid = avg_valid_steps * len(train_loader.dataset)
    total_valid_tokens_processed = est_train_valid * (epoch + 1 - start_epoch)
    
    print(f"\n{'='*60}")
    print(f"🏁 TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"Epochs run:              {epoch + 1 - start_epoch}")
    print(f"Batches processed:       {total_train_batches:,}")
    print(f"Est. valid timesteps seen: {total_valid_tokens_processed:,.0f}")
    print(f"Best val loss:           {best_val_loss:.4f}")
    print(f"📁 Checkpoints saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()