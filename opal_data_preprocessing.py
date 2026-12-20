"""
OPAL Data Preprocessing Script using Metamon (Gen 4 OU)

This script downloads and prepares Pokémon Showdown battle data for OPAL training.
It uses Metamon's pre-parsed RL-ready trajectories (recommended approach).

Run from the OPAL project directory:
    python opal_data_preprocessing.py

Requirements:
    - METAMON_CACHE_DIR environment variable set
    - metamon package installed (pip install -e /path/to/jg-metamon)
    - ~50-100 GB free disk space for Gen 1-4 OU data (Gen 4 is largest)
"""

import os
import sys
import argparse
import traceback
from pathlib import Path

# Add jg-metamon to path if not installed as package
METAMON_PATH = Path(__file__).parent / "jg-metamon"
if METAMON_PATH.exists():
    sys.path.insert(0, str(METAMON_PATH))

try:
    from metamon.data.download import (
        download_parsed_replays,
        download_teams,
        download_usage_stats,
        get_active_dataset_versions,
        METAMON_CACHE_DIR
    )
    from metamon.data import ParsedReplayDataset
    from metamon.interface import (
        DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward,
        TokenizedObservationSpace
    )
    from metamon.tokenizer import get_tokenizer
    from metamon.env import get_metamon_teams
except ImportError as e:
    print(f"❌ Failed to import metamon: {e}")
    print("Install it first: cd jg-metamon && pip install -e .")
    sys.exit(1)


def check_cache_dir():
    """Verify METAMON_CACHE_DIR is set and has space."""
    if METAMON_CACHE_DIR is None:
        print("❌ METAMON_CACHE_DIR environment variable is not set!")
        print("  export METAMON_CACHE_DIR=/path/to/large/disk/metamon_cache")
        return False

    cache_path = Path(METAMON_CACHE_DIR)
    cache_path.mkdir(parents=True, exist_ok=True)

    # Check available space (rough estimate)
    try:
        import shutil
        free_gb = shutil.disk_usage(cache_path).free / (1024**3)
        if free_gb < 10:
            print(f"⚠️  Only {free_gb:.1f} GB free in {cache_path} "
                  "(50-100 GB recommended for Gen 1-4 OU data)")
    except Exception:
        pass

    return True


def download_gen4ou_data(version="v4", force=False):
    """Download all Gen 4 OU datasets needed for OPAL."""
    print("Downloading Gen 4 OU data...")

    # 1. Parsed Replays (Main Training Data) - MOST IMPORTANT
    try:
        download_parsed_replays(
            battle_format="gen4ou",
            version=version,
            force_download=force
        )
    except Exception as e:
        print(f"❌ Failed to download parsed replays: {e}")
        return False

    # 2. Team Sets (for Evaluation) - Gen 4 has ALL team sets
    team_sets = ["competitive", "paper_variety", "paper_replays", "modern_replays"]
    for set_name in team_sets:
        try:
            download_teams(
                battle_format="gen4ou",
                set_name=set_name,
                version="v3",
                force_download=force
            )
        except Exception as e:
            print(f"⚠️  Failed to download {set_name} teams: {e}")

    # 3. Usage Stats (for Team Prediction)
    try:
        download_usage_stats(
            gen=4,
            version="v2",
            force_download=force
        )
    except Exception as e:
        print(f"⚠️  Failed to download usage stats: {e}")

    # 4. Verify downloads
    try:
        get_active_dataset_versions()
    except Exception as e:
        print(f"⚠️  Could not verify dataset versions: {e}")

    return True


def test_dataset_loading():
    """Test that the dataset loads correctly."""
    try:
        # Raw observations
        dset_raw = ParsedReplayDataset(
            observation_space=DefaultObservationSpace(),
            action_space=DefaultActionSpace(),
            reward_function=DefaultShapedReward(),
            formats=["gen4ou"],
            max_seq_len=512,  # Gen 4 battles can be longer
            min_rating=1300,  # Higher threshold - more high-level battles available
            wins_losses_both="both",
            verbose=True,
        )
        obs_raw, actions_raw, rewards_raw, dones_raw = dset_raw[0]
        print(f"Raw dataset: {len(dset_raw)} battles "
              f"(sample length: {len(rewards_raw)} turns)")

        # Tokenized observations (recommended for OPAL; v0 tokenizer for Gen 1-4)
        dset_tok = ParsedReplayDataset(
            observation_space=TokenizedObservationSpace(
                DefaultObservationSpace(),
                tokenizer=get_tokenizer("DefaultObservationSpace-v0"),  # Gen 1-4 vocab
            ),
            action_space=DefaultActionSpace(),
            reward_function=DefaultShapedReward(),
            formats=["gen4ou"],
            max_seq_len=512,
            min_rating=1300,
        )
        obs, actions, rewards, dones = dset_tok[0]
        print(f"Tokenized dataset: {len(dset_tok)} battles "
              f"(sample length: {len(rewards)} turns)")

        return True

    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        traceback.print_exc()
        return False


def test_team_loading():
    """Test loading team sets for evaluation."""
    try:
        # Gen 4 has ALL team sets available
        for set_name in ["competitive", "paper_variety", "paper_replays", "modern_replays"]:
            team_set = get_metamon_teams("gen4ou", set_name)
            num_teams = len(team_set.team_files)
            if num_teams == 0:
                print(f"⚠️  {set_name}: no teams loaded")
        return True
    except Exception as e:
        print(f"❌ Failed to load teams: {e}")
        traceback.print_exc()
        return False


def create_dataloader_example():
    """Create example DataLoader code for OPAL training."""
    dataloader_code = '''
# Example DataLoader for OPAL Training (Gen 4 OU)
# Save this as opal_dataloader.py and import in your training script

import torch
import numpy as np
from torch.utils.data import DataLoader
from metamon.data import ParsedReplayDataset
from metamon.interface import (
    DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward,
    TokenizedObservationSpace
)
from metamon.tokenizer import get_tokenizer


def opal_collate_fn(batch):
    """Custom collate function for variable-length sequences."""
    max_len = max(len(item[2]) for item in batch)
    
    padded_text = []
    padded_numerical = []
    padded_chosen = []
    padded_legal = []
    padded_missing = []
    padded_rewards = []
    padded_dones = []
    attention_mask = []
    
    for obs_dict, action_dict, rewards, dones in batch:
        seq_len = len(rewards)
        pad_len = max_len - seq_len
        
        text_seq = obs_dict["text"]
        padded_text.append(text_seq + [""] * pad_len)
        
        num_seq = obs_dict["numerical"]
        num_dim = num_seq[0].shape[0] if seq_len > 0 else 0
        padded_numerical.append(
            num_seq + [np.zeros(num_dim)] * pad_len
        )
        
        padded_chosen.append(action_dict["chosen"] + [-1] * pad_len)
        padded_legal.append(action_dict["legal"] + [set()] * pad_len)
        padded_missing.append(action_dict["missing"] + [True] * pad_len)
        
        padded_rewards.append(np.pad(rewards, (0, pad_len), constant_values=0))
        padded_dones.append(np.pad(dones, (0, pad_len), constant_values=True))
        
        attention_mask.append([1] * seq_len + [0] * pad_len)
    
    return {
        "text": padded_text,
        "numerical": torch.tensor(padded_numerical),
        "chosen_actions": torch.tensor(padded_chosen),
        "legal_actions": padded_legal,
        "missing_actions": torch.tensor(padded_missing),
        "rewards": torch.tensor(padded_rewards),
        "dones": torch.tensor(padded_dones),
        "attention_mask": torch.tensor(attention_mask),
    }


# Create DataLoader for Gen 4 OU
dset = ParsedReplayDataset(
    observation_space=TokenizedObservationSpace(
        DefaultObservationSpace(),
        tokenizer=get_tokenizer("DefaultObservationSpace-v0"),  # Gen 1-4 vocab
    ),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    formats=["gen4ou"],
    max_seq_len=512,      # Gen 4 battles can be longer
    min_rating=1300,      # Higher threshold - more high-level battles
    shuffle=True,
)

loader = DataLoader(dset, batch_size=16, collate_fn=opal_collate_fn, num_workers=4)

# Usage in training loop:
for batch in loader:
    text_obs = batch["text"]           # List[List[str]] - for LLM context
    num_obs = batch["numerical"]       # Tensor[batch, seq, features] - for RL policy
    chosen = batch["chosen_actions"]   # Tensor[batch, seq] - opponent actions
    legal = batch["legal_actions"]     # List[List[Set[int]]] - legal action masks
    missing = batch["missing_actions"] # Tensor[batch, seq] - hidden action flags
    rewards = batch["rewards"]         # Tensor[batch, seq] - shaped rewards
    dones = batch["dones"]             # Tensor[batch, seq] - episode ends
    mask = batch["attention_mask"]     # Tensor[batch, seq] - padding mask
    
    # Your OPAL forward pass here...
    break
'''

    output_path = Path(__file__).parent / "opal_dataloader_example.py"
    with open(output_path, "w") as f:
        f.write(dataloader_code)

    print(f"Example DataLoader saved to: {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="OPAL Data Preprocessing using Metamon (Gen 4 OU)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python opal_data_preprocessing.py                    # Download & test all
  python opal_data_preprocessing.py --download-only    # Only download data
  python opal_data_preprocessing.py --test-only        # Only test loading
  python opal_data_preprocessing.py --force            # Force re-download
        """
    )
    parser.add_argument(
        "--download-only", action="store_true",
        help="Only download data, skip loading tests"
    )
    parser.add_argument(
        "--test-only", action="store_true",
        help="Only test loading existing data, skip downloads"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-download even if data exists"
    )
    parser.add_argument(
        "--version", type=str, default="v4",
        help="Parsed replay version to download (default: v4)"
    )

    args = parser.parse_args()

    if not check_cache_dir():
        sys.exit(1)

    success = True

    if not args.test_only:
        success &= download_gen4ou_data(version=args.version, force=args.force)

    if not args.download_only:
        success &= test_dataset_loading()
        success &= test_team_loading()
        success &= create_dataloader_example()

    if success:
        print("✅ OPAL data preprocessing complete (Gen 4 OU)")
    else:
        print("❌ Some steps failed - check errors above")
        sys.exit(1)


if __name__ == "__main__":
    main()
