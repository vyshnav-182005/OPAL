"""
OPAL Player Behaviour Model
===========================
Trains a sequence model to predict a player's next action from parsed replay
trajectories (Metamon ParsedReplayDataset, tokenized DefaultObservationSpace).

Input per turn (from TokenizedObservationSpace):
    obs["text_tokens"]  -> int array [87]  (fixed layout: active mon, 4 moves,
                                            5 bench mons, opponent, field, prev moves)
    obs["numbers"]      -> float array [48]
Each token is embedded together with a learned "slot" embedding (its position
inside the turn), so the model knows *which* move / bench slot a token belongs to.
Turn vectors are then fed to a causal transformer over the battle history.

Run (inside WSL, from the OPAL folder, after `pip install -e external/jg-metamon -e .`):
    export METAMON_CACHE_DIR=/mnt/c/Users/vyshn/Projects/Datasets/metamon_cache
    python -m opal.player_model --output-dir opal_checkpoints/opponent_model_v2
"""

import os
import sys
import copy
import zlib
import math
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

os.environ.setdefault("METAMON_ALLOW_ANY_POKE_ENV", "True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from tqdm import tqdm

try:
    from metamon.data import ParsedReplayDataset
    from metamon.interface import (
        DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward,
        TokenizedObservationSpace,
    )
    from metamon.tokenizer import get_tokenizer
except ImportError as e:
    print(f"❌ Failed to import metamon: {e}")
    print("Install it first: pip install -e external/jg-metamon")
    sys.exit(1)


NUM_TEXT_TOKENS = 87   # DefaultObservationSpace().tokenizable["text"]
NUM_NUMBERS = 48       # DefaultObservationSpace numerical features
NUM_REAL_ACTIONS = 9   # gen1-4: 0-3 = move slots, 4-8 = switch slots (9-12 unused)
MASK_VALUE = -1e9      # finite (not -inf) so label smoothing / bf16 stay NaN-free


# ============================================================
# 1. DATASET WRAPPER
# ============================================================

def battle_id_from_path(path: str) -> str:
    """'178112-gen4ou-2376180226_1389_p1_vs_p2_05-31-2025_WIN.json.lz4' -> '178112-gen4ou-2376180226'.
    Both players' perspectives of one battle share this id."""
    return os.path.basename(path).split("_")[0]


def split_by_battle(base: ParsedReplayDataset, val_split: float, seed: int,
                    max_battles: Optional[int] = None) -> Tuple[ParsedReplayDataset, ParsedReplayDataset]:
    """Split files so both perspectives of a battle land on the same side (no train/val leakage)."""
    files = list(base.filenames)
    if max_battles is not None and max_battles < len(files):
        rng = np.random.default_rng(seed)
        files = [files[i] for i in rng.choice(len(files), max_battles, replace=False)]
    threshold = int(val_split * 10_000)
    train_files, val_files = [], []
    for f in files:
        h = zlib.crc32(f"{seed}:{battle_id_from_path(f)}".encode()) % 10_000
        (val_files if h < threshold else train_files).append(f)
    train_ds, val_ds = copy.copy(base), copy.copy(base)
    train_ds.filenames, val_ds.filenames = train_files, val_files
    return train_ds, val_ds


class PlayerModelDataset(Dataset):
    """
    Wraps ParsedReplayDataset and yields per-battle tensors:
        tokens [T, 87] (shifted +1 so unknown=-1 -> 0), numbers [T, 48],
        actions [T], legal_mask [T, A], valid_mask [T].
    No up-front pass over the data: missing actions are handled by valid_mask.
    Battles that fail to load return None and are skipped by the collate fn.
    """
    def __init__(self, metamon_dataset: ParsedReplayDataset):
        self.metamon_dataset = metamon_dataset
        self.action_dim = int(metamon_dataset.action_space.gym_space.n)

    def __len__(self) -> int:
        return len(self.metamon_dataset)

    def __getitem__(self, idx: int) -> Optional[Dict]:
        try:
            obs_dict, action_dict, _, _ = self.metamon_dataset[idx]
        except Exception as e:  # corrupt / unparsable file
            print(f"⚠️  Skipping {self.metamon_dataset.filenames[idx]}: {type(e).__name__}: {e}")
            return None

        chosen = action_dict["chosen"]
        seq_len = len(chosen)
        if seq_len == 0:
            return None

        # obs has one more entry than actions (final state); obs[t] pairs with action[t]
        tokens = np.stack(obs_dict["text_tokens"][:seq_len]).astype(np.int64) + 1  # -1 (unknown) -> 0
        tokens = np.clip(tokens, 0, None)
        numbers = np.stack(obs_dict["numbers"][:seq_len]).astype(np.float32)

        legal_mask = torch.zeros(seq_len, self.action_dim, dtype=torch.bool)
        for t, legal_set in enumerate(action_dict["legal"]):
            for a in legal_set:
                if 0 <= a < self.action_dim:
                    legal_mask[t, a] = True

        actions = torch.tensor(chosen, dtype=torch.long)
        valid = [
            (not m) and 0 <= c < self.action_dim and bool(legal_mask[t, c])
            for t, (m, c) in enumerate(zip(action_dict["missing"], chosen))
        ]
        return {
            "tokens": torch.from_numpy(tokens),         # [T, 87]
            "numbers": torch.from_numpy(numbers),       # [T, 48]
            "actions": actions,                         # [T]
            "legal_mask": legal_mask,                   # [T, A]
            "valid_mask": torch.tensor(valid, dtype=torch.bool),  # [T]
            "seq_len": seq_len,
        }


def collate_opponent_batch(batch: List[Optional[Dict]]) -> Optional[Dict]:
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    B = len(batch)
    T = max(b["seq_len"] for b in batch)
    A = batch[0]["legal_mask"].shape[1]

    tokens = torch.zeros(B, T, NUM_TEXT_TOKENS, dtype=torch.long)
    numbers = torch.zeros(B, T, NUM_NUMBERS, dtype=torch.float32)
    actions = torch.full((B, T), -1, dtype=torch.long)
    legal = torch.zeros(B, T, A, dtype=torch.bool)
    valid = torch.zeros(B, T, dtype=torch.bool)
    attn = torch.zeros(B, T, dtype=torch.bool)
    for i, b in enumerate(batch):
        L = b["seq_len"]
        tokens[i, :L] = b["tokens"]
        numbers[i, :L] = b["numbers"]
        actions[i, :L] = b["actions"]
        legal[i, :L] = b["legal_mask"]
        valid[i, :L] = b["valid_mask"]
        attn[i, :L] = True
    # padded steps get one legal action so masked logits never become all -1e9
    legal[~attn] = False
    legal[..., 0] |= ~attn
    return {
        "tokens": tokens, "numbers": numbers, "actions": actions,
        "legal_mask": legal, "valid_mask": valid & attn, "attention_mask": attn,
    }


# ============================================================
# 2. MODEL
# ============================================================

class TurnEncoder(nn.Module):
    """Embeds one turn: token embedding + slot (position-in-turn) embedding, flattened,
    concatenated with the 48 numerical features, projected to d_model."""
    def __init__(self, vocab_size: int, d_model: int, tok_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size + 1, tok_dim, padding_idx=0)  # +1: index 0 = unknown/pad
        self.slot_emb = nn.Parameter(torch.randn(NUM_TEXT_TOKENS, tok_dim) * 0.02)
        self.proj = nn.Sequential(
            nn.Linear(NUM_TEXT_TOKENS * tok_dim + NUM_NUMBERS, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, tokens: torch.Tensor, numbers: torch.Tensor) -> torch.Tensor:
        e = self.tok_emb(tokens) + self.slot_emb          # [B, T, 87, tok_dim]
        x = torch.cat([e.flatten(2), numbers], dim=-1)    # [B, T, 87*tok_dim + 48]
        return self.proj(x)                               # [B, T, d_model]


class PlayerTransformer(nn.Module):
    """Turn encoder -> causal transformer over the battle -> action logits."""
    def __init__(
        self,
        vocab_size: int,
        action_dim: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 512,
        tok_dim: int = 32,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.turn_encoder = TurnEncoder(vocab_size, d_model, tok_dim, dropout)
        self.pos_encoding = nn.Parameter(torch.randn(max_seq_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.action_head = nn.Linear(d_model, action_dim)
        self.register_buffer(
            "causal_mask", torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool(),
            persistent=False,
        )

    def encode(self, tokens, numbers, attention_mask) -> torch.Tensor:
        """Battle-history features for every turn: [B, T, d_model]. Reused by opal.opponent_model."""
        T = tokens.shape[1]
        x = self.turn_encoder(tokens, numbers) + self.pos_encoding[:T].unsqueeze(0)
        x = self.transformer(x, mask=self.causal_mask[:T, :T], src_key_padding_mask=~attention_mask)
        return self.final_norm(x)

    def forward(self, tokens, numbers, attention_mask) -> torch.Tensor:
        return self.action_head(self.encode(tokens, numbers, attention_mask))  # [B, T, A]


# Old names, kept so older notebooks/scripts still import.
OpponentTransformer = PlayerTransformer
OpponentModelDataset = PlayerModelDataset


# ============================================================
# 3. LOSS + METRICS
# ============================================================

def opponent_loss(logits, targets, legal_mask, valid_mask, label_smoothing: float = 0.0):
    """Cross-entropy on valid (non-missing, non-pad) steps with illegal actions masked out.
    Returns loss plus the masked logits/targets of the valid steps for metric accumulation."""
    A = logits.shape[-1]
    logits = logits.float().masked_fill(~legal_mask, MASK_VALUE)
    sel = valid_mask
    lv, tv = logits[sel], targets[sel]
    if tv.numel() == 0:
        return logits.sum() * 0.0, lv, tv
    if label_smoothing > 0:
        # smooth only over legal actions
        lm = legal_mask[sel].float()
        logp = F.log_softmax(lv, dim=-1)
        nll = -logp.gather(1, tv[:, None]).squeeze(1)
        smooth = -(logp * lm).sum(-1) / lm.sum(-1).clamp(min=1)
        loss = ((1 - label_smoothing) * nll + label_smoothing * smooth).mean()
    else:
        loss = F.cross_entropy(lv, tv)
    return loss, lv, tv


class MetricTracker:
    def __init__(self, action_dim: int):
        self.A = action_dim
        self.loss_sum = 0.0
        self.n = 0
        self.correct = 0
        self.top3 = 0
        self.move_n = self.move_correct = 0
        self.switch_n = self.switch_correct = 0
        self.conf = torch.zeros(action_dim, action_dim, dtype=torch.long)  # [true, pred]

    @torch.no_grad()
    def update(self, loss: float, lv: torch.Tensor, tv: torch.Tensor):
        n = tv.numel()
        if n == 0:
            return
        pred = lv.argmax(-1)
        hit = pred == tv
        k = min(3, lv.shape[-1])
        self.loss_sum += loss * n
        self.n += n
        self.correct += hit.sum().item()
        self.top3 += (lv.topk(k, -1).indices == tv[:, None]).any(-1).sum().item()
        is_move = tv < 4
        self.move_n += is_move.sum().item()
        self.move_correct += hit[is_move].sum().item()
        self.switch_n += (~is_move).sum().item()
        self.switch_correct += hit[~is_move].sum().item()
        idx = (tv * self.A + pred).cpu()
        self.conf += torch.bincount(idx, minlength=self.A * self.A).view(self.A, self.A)

    def summary(self) -> Dict:
        tp = self.conf.diag().float()
        fp = self.conf.sum(0).float() - tp
        fn = self.conf.sum(1).float() - tp
        f1 = (2 * tp / (2 * tp + fp + fn).clamp(min=1)).tolist()
        real = f1[:NUM_REAL_ACTIONS]
        return {
            "loss": self.loss_sum / max(self.n, 1),
            "accuracy": self.correct / max(self.n, 1),
            "top3_accuracy": self.top3 / max(self.n, 1),
            "move_accuracy": self.move_correct / max(self.move_n, 1),
            "switch_accuracy": self.switch_correct / max(self.switch_n, 1),
            "macro_f1": sum(real) / len(real),
            "per_action_f1": [round(x, 4) for x in real],
            "tokens": self.n,
        }


def format_metrics(m: Dict) -> str:
    return (f"Loss={m['loss']:.4f} Acc={m['accuracy']:.4f} Top3={m['top3_accuracy']:.4f} "
            f"MoveAcc={m['move_accuracy']:.4f} SwitchAcc={m['switch_accuracy']:.4f} "
            f"MacroF1={m['macro_f1']:.4f}")


# ============================================================
# 4. TRAIN / EVAL LOOPS
# ============================================================

def _to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(model, loader, optimizer, device, scheduler, args) -> Dict:
    model.train()
    tracker = MetricTracker(model.action_dim)
    use_amp = args.amp and device.type == "cuda"
    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        if batch is None:
            continue
        b = _to(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(b["tokens"], b["numbers"], b["attention_mask"])
        loss, lv, tv = opponent_loss(logits, b["actions"], b["legal_mask"], b["valid_mask"], args.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()
        tracker.update(loss.item(), lv.detach(), tv)
        if tracker.n:
            pbar.set_postfix({"loss": f"{tracker.loss_sum / tracker.n:.3f}",
                              "acc": f"{tracker.correct / tracker.n:.3f}"})
    return tracker.summary()


@torch.no_grad()
def evaluate(model, loader, device, args) -> Dict:
    model.eval()
    tracker = MetricTracker(model.action_dim)
    use_amp = args.amp and device.type == "cuda"
    for batch in tqdm(loader, desc="Evaluating", leave=False):
        if batch is None:
            continue
        b = _to(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(b["tokens"], b["numbers"], b["attention_mask"])
        loss, lv, tv = opponent_loss(logits, b["actions"], b["legal_mask"], b["valid_mask"])
        tracker.update(loss.item(), lv, tv)
    return tracker.summary()


# ============================================================
# 5. DATA SETUP
# ============================================================

def default_dset_root() -> Optional[str]:
    cache = os.environ.get("METAMON_CACHE_DIR")
    return os.path.join(cache, "parsed-replays") if cache else None


def build_dataloaders(args) -> Tuple[DataLoader, DataLoader, int, int]:
    dset_root = args.dset_root or default_dset_root()
    if dset_root is None or not os.path.isdir(os.path.join(dset_root, args.format)):
        print(f"❌ Could not find parsed replays at {dset_root}/{args.format}. "
              f"Set METAMON_CACHE_DIR or pass --dset-root.")
        sys.exit(1)

    print(f"📥 Loading ParsedReplayDataset: {args.format} from {dset_root}")
    tokenizer = get_tokenizer(args.tokenizer)
    base = ParsedReplayDataset(
        observation_space=TokenizedObservationSpace(DefaultObservationSpace(), tokenizer=tokenizer),
        action_space=DefaultActionSpace(),
        reward_function=DefaultShapedReward(),
        dset_root=dset_root,
        formats=[args.format],
        max_seq_len=args.max_seq_len,
        min_rating=args.min_rating,
        shuffle=False,
    )
    train_base, val_base = split_by_battle(base, args.val_split, args.seed, args.max_battles)
    train_ds, val_ds = PlayerModelDataset(train_base), PlayerModelDataset(val_base)

    common = dict(collate_fn=collate_opponent_batch, num_workers=args.num_workers,
                  pin_memory=True, persistent_workers=args.num_workers > 0)
    if args.num_workers > 0:
        common["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **common)

    action_dim = int(base.action_space.gym_space.n)
    vocab_size = len(tokenizer)

    print(f"\n{'=' * 60}")
    print("📊 DATASET SUMMARY")
    print(f"{'=' * 60}")
    print(f"Files after rating filter (min_rating={args.min_rating}): {len(base.filenames):>10,}")
    print(f"Train battles (perspectives):  {len(train_ds):>10,}")
    print(f"Val battles (perspectives):    {len(val_ds):>10,}  (split by battle id)")
    print(f"Train batches/epoch:           {len(train_loader):>10,}")
    print(f"Tokenizer: {args.tokenizer} (vocab {vocab_size}), action dim {action_dim}")

    # quick check of unknown-token rate on a few battles
    unk, tot = 0, 0
    for i in range(min(20, len(train_ds))):
        item = train_ds[i]
        if item is not None:
            unk += (item["tokens"] == 0).sum().item()
            tot += item["tokens"].numel()
    if tot:
        print(f"Unknown-token rate (20 sampled battles): {unk / tot:.2%}")
    print(f"{'=' * 60}\n")
    return train_loader, val_loader, vocab_size, action_dim


def save_checkpoint(model, optimizer, scheduler, epoch, metrics, config, path: Path, best_val_loss):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "metrics": metrics,
        "config": config,
        "best_val_loss": best_val_loss,
    }, path)
    print(f"💾 Saved checkpoint: {path}")


# ============================================================
# 6. MAIN
# ============================================================

def main():
    p = argparse.ArgumentParser(description="OPAL Player Behaviour Model Training")
    p.add_argument("--format", type=str, default="gen4ou")
    p.add_argument("--dset-root", type=str, default=None,
                   help="Folder containing <format>/ parsed replays (default: $METAMON_CACHE_DIR/parsed-replays)")
    p.add_argument("--tokenizer", type=str, default="DefaultObservationSpace-v1")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--tok-dim", type=int, default=32, help="Per-token embedding size in the turn encoder")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--min-rating", type=int, default=None,
                   help="Minimum rating (default: none; unrated games count as 1000)")
    p.add_argument("--max-battles", type=int, default=None,
                   help="Use a random subset of this many files (for quick experiments)")
    p.add_argument("--val-split", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--no-amp", dest="amp", action="store_false", help="Disable bf16 autocast")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--output-dir", type=str, default="opal_checkpoints/opponent_model_v2")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to evaluate or resume from")
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          (args.device if args.device != "auto" else "cpu"))
    print(f"🖥️  Device: {device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_loader, val_loader, vocab_size, action_dim = build_dataloaders(args)

    model = PlayerTransformer(
        vocab_size=vocab_size, action_dim=action_dim, d_model=args.d_model,
        n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_model * 4,
        dropout=args.dropout, max_seq_len=args.max_seq_len, tok_dim=args.tok_dim,
    ).to(device)
    print(f"🧠 Model: {sum(p.numel() for p in model.parameters()):,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(len(train_loader) * args.epochs, 1)
    warmup = min(args.warmup_steps, total_steps // 10 + 1)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch, best_val_loss = 0, float("inf")
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if not args.eval_only:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"📂 Loaded checkpoint from epoch {ckpt['epoch']}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.update({"vocab_size": vocab_size, "action_dim": action_dim,
                   "num_text_tokens": NUM_TEXT_TOKENS, "num_numbers": NUM_NUMBERS})
    if not args.eval_only:
        with open(output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)

    if args.eval_only:
        m = evaluate(model, val_loader, device, args)
        print(f"📊 Val: {format_metrics(m)}")
        print(f"   Per-action F1 (0-3 moves, 4-8 switches): {m['per_action_f1']}")
        return

    patience_left, patience = 3, 3
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'=' * 50}\nEpoch {epoch + 1}/{args.epochs}\n{'=' * 50}")
        tr = train_one_epoch(model, train_loader, optimizer, device, scheduler, args)
        va = evaluate(model, val_loader, device, args)
        print(f"📈 Train: {format_metrics(tr)}")
        print(f"📉 Val:   {format_metrics(va)}")
        print(f"   Val per-action F1 (0-3 moves, 4-8 switches): {va['per_action_f1']}")

        metrics = {"train": tr, "val": va}
        if va["loss"] < best_val_loss - 1e-4:
            best_val_loss = va["loss"]
            patience_left = patience
            save_checkpoint(model, optimizer, scheduler, epoch, metrics, config,
                            output_dir / "best_model.pt", best_val_loss)
            print(f"🏆 New best val loss: {best_val_loss:.4f}")
        else:
            patience_left -= 1
        save_checkpoint(model, optimizer, scheduler, epoch, metrics, config,
                        output_dir / "latest_model.pt", best_val_loss)
        with open(output_dir / "history.jsonl", "a") as f:
            f.write(json.dumps({"epoch": epoch, **metrics}, default=str) + "\n")
        if patience_left <= 0:
            print("⏹️  Early stopping: val loss stopped improving.")
            break

    print(f"\n🏁 Training complete. Best val loss {best_val_loss:.4f}. Checkpoints in {output_dir}")


if __name__ == "__main__":
    main()
