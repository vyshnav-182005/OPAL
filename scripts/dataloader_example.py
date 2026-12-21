
# Example DataLoader for OPAL Training (Gen 4 OU)
# Reference example: how to batch metamon ParsedReplayDataset for OPAL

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
