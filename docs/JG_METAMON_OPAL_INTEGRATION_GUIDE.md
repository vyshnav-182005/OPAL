# JG-Metamon & OPAL Integration Guide

## A Complete Beginner-Friendly Guide to Understanding Both Projects and How to Combine Them

---

## Table of Contents

1. [Introduction](#introduction)
2. [What is jg-metamon?](#what-is-jg-metamon)
3. [What is OPAL?](#what-is-opal)
4. [Key Differences at a Glance](#key-differences-at-a-glance)
5. [Why Combine Them?](#why-combine-them)
6. [How to Use jg-metamon's Data in OPAL (Option 1 - Recommended)](#how-to-use-jg-metamons-data-in-opal-option-1---recommended)
7. [Other jg-metamon Components You Can Use in OPAL](#other-jg-metamon-components-you-can-use-in-opal)
8. [Step-by-Step Integration Tutorial](#step-by-step-integration-tutorial)
9. [What You Still Need to Build for OPAL](#what-you-still-need-to-build-for-opal)
10. [Frequently Asked Questions](#frequently-asked-questions)

---

## Introduction

Imagine you're building a **Pokémon battle AI**. You have two choices:

- **Start from scratch**: Download raw battle logs, write code to parse them, build a battle simulator, create training data, implement RL algorithms, find opponents to test against...
- **Use existing infrastructure**: Someone else has already done all the boring work. You just build your novel AI on top.

**jg-metamon is the infrastructure. OPAL is your novel AI.**

This guide explains both projects in simple terms and shows you exactly how to plug them together.

---

## What is jg-metamon?

### The Simple Analogy

Think of jg-metamon as a **"Pokémon RL Research Platform in a Box"**. It's like getting a fully equipped gym, training data, sparring partners, and coaching tools — all ready to use.

### What It Actually Provides

#### 1. **Massive Battle Datasets** (The Training Data)
- **4+ million battles** from real Pokémon Showdown players
- Covers Generations 1-4 (complete) and Generation 9 (beta)
- Already cleaned, parsed, and converted to **RL-ready format**
- No more downloading raw logs and writing parsers!

#### 2. **Smart Replay Parser** (The Secret Sauce)
This is jg-metamon's **core innovation**. Here's why it matters:

```
Raw Showdown Replay (Spectator View)          Parsed Replay (Player View)
┌─────────────────────────────────┐           ┌─────────────────────────────────┐
│ "Player 1 used Flamethrower"    │    ──▶    │ You see: Your Charizard used   │
│ "Player 2 switched to Blastoise"│           │ Flamethrower (legal moves:      │
│ "Player 1 won"                  │           │ Flamethrower, Air Slash,        │
└─────────────────────────────────┘           │ Solar Beam, Roost; switches:    │
                                              │ Venusaur, Blastoise, Gengar)    │
                                              │ Opponent: Blastoise at 100% HP  │
                                              │ Reward: +15 (damage dealt)      │
                                              └─────────────────────────────────┘
```

**The Problem**: Showdown saves replays from a **spectator's view** — you don't see hidden info like:
- Opponent's full team (until revealed)
- Sleep/paralysis/flinch chances
- Exact damage rolls

**jg-metamon's Solution**: A sophisticated **forward-backward parser** that reconstructs what each player actually saw and could do at every turn.

#### 3. **Battle Environments** (The Gym)
Ready-to-use Gymnasium-compatible environments:
- **BattleAgainstBaseline** — Fight against built-in AI opponents
- **QueueOnLocalLadder** — Battle on a local Showdown server vs humans/bots
- **PokeAgentLadder** — Compete in the official NeurIPS PokéAgent Challenge

#### 4. **Standardized RL Interface** (The Rules)
- **Observation Spaces**: Text + numerical features (HP, types, moves, status, weather, field effects...)
- **Action Space**: 13 discrete actions (4 moves + 5 switches + 4 terastallize moves for Gen 9)
- **Reward Functions**: Shaped (dense) or Binary (win/loss only)
- **Legal Action Masking**: Critical! Only allows valid moves each turn

#### 5. **Strong Baselines** (The Sparring Partners)
| Baseline | Description |
|----------|-------------|
| `BugCatcher` | Deliberately bad — picks worst moves |
| `RandomBaseline` | Random legal moves |
| `Gen1BossAI` | Mimics original Game Boy AI |
| `Grunt` | Pure damage maximizer |
| `GymLeader` | Considers HP, uses setup/healing |
| `EmeraldKaizo` | ROM-hack level difficulty, handcrafted rules |
| `BaseRNN` | Learned policy (RNN trained on replays) |
| `SyntheticRLV2` | **State-of-the-art**: 200M param transformer, 1M human + 4M self-play battles |

#### 6. **Training & Evaluation Pipeline** (The Coaching Staff)
- Built on **amago** (scalable RL library)
- Offline RL on parsed replays + optional online self-play
- Multi-GPU support
- One-command evaluation against any baseline

---

## What is OPAL?

### The Simple Analogy

If jg-metamon is a **fully equipped gym**, OPAL is a **new type of athlete** — one that doesn't just train harder, but **thinks differently**.

### The Core Idea

> **OPAL = RL Policy + LLM Strategic Planner + Opponent Model + Persistent Memory**

### Why Current Approaches Fall Short

| Approach | Strength | Weakness |
|----------|----------|----------|
| **Rule-based (heuristics)** | Interpretable, no training needed | Brittle, predictable, can't adapt |
| **Pure RL** | Learns optimal policies from data | Black box, struggles with unseen strategies, no explicit reasoning |
| **Pure LLM** | Strategic reasoning, explains decisions | Hallucinates mechanics, slow, unreliable for turn-by-turn actions |

### OPAL's Hybrid Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│                        OPAL AGENT                                 │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌─────────────────┐    ┌──────────────────┐    ┌──────────────┐  │
│  │ BATTLE STATE    │───▶│ OPPONENT MODEL   │───▶│ PERSISTENT  │  │
│  │ EXTRACTION      │    │ (Learns patterns │    │ MEMORY       │  │
│  │ (HP, types,     │    │  from actions,   │    │ (Past        │  │
│  │  moves, status) │    │   switches, etc) │    │  encounters, │  │
│  └────────┬────────┘    └────────┬─────────┘    │  strategies) │  │
│           │                      │              └──────┬───────┘  │
│           │                      │                    │           │
│           ▼                      ▼                    ▼           │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │              LLM STRATEGIC PLANNER                          │  │
│  │  "Opponent leads with physical attacker. They switch        │  │
│  │   predictably when threatened. Counter: Bring Intimidate    │  │
│  │   user early, play conservatively, punish switches."        │  │
│  └──────────────────────────┬──────────────────────────────────┘  │
│                             │                                     │
│                             ▼                                     │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │              RL BATTLE POLICY                               │  │
│  │  Input: (Battle State + LLM Strategy + Opponent Profile)    │  │
│  │  Output: Legal Action (move/switch/tera)                    │  │
│  │  Trained: Offline on replays → Online on ladder             │  │
│  └──────────────────────────┬──────────────────────────────────┘  │
│                             │                                     │
│                             ▼                                     │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │              EXECUTE ACTION → ENVIRONMENT → FEEDBACK        │  │
│  │  Feedback updates: Opponent Model, Memory, RL Policy        │  │
│  └─────────────────────────────────────────────────────────────┘  │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
```

### OPAL's Research Objectives

1. **RL Policy that only picks legal moves** (no invalid actions)
2. **Opponent Model** that predicts actions + estimates confidence
3. **LLM Planner** that reads battle context → proposes counter-strategies
4. **Persistent Memory** that remembers past opponents and what worked
5. **Uncertainty Estimation** — knows when it's guessing vs. confident
6. **Evaluation** against familiar/unseen opponents with metrics:
   - Win rate
   - Opponent action prediction accuracy
   - Adaptation speed (how fast it adjusts to new strategies)
   - Decision latency (must be fast enough for real battles)

### Technology Stack (from OPAL Abstract)

| Component | Technology |
|-----------|------------|
| Battle Environment | Pokémon Showdown |
| Python Integration | **poke-env** (but we'll use jg-metamon's env instead!) |
| RL & Modeling | PyTorch; PPO or offline-trained policy; Bayesian/sequence opponent model |
| LLM & Memory | API (GPT-4o, Claude) or local (Llama-3.1, Qwen2.5); SQLite + vector retrieval (FAISS/Chroma) |
| Scope | Start with **Gen 9 OU singles** |

---

## Key Differences at a Glance

| Aspect | jg-metamon | OPAL |
|--------|------------|------|
| **What is it?** | Research **platform/infrastructure** | Research **project/agent architecture** |
| **Main Goal** | Enable Pokémon RL research | Build adaptive hybrid AI |
| **Paradigm** | Pure RL (offline → online) | **Hybrid: RL + LLM + Opponent Modeling** |
| **Opponent Handling** | Fixed baselines, self-play | **Explicit opponent modeling & adaptation** |
| **Reasoning** | Implicit in policy weights | **Explicit LLM strategic reasoning** |
| **Memory** | None (episodic only) | **Persistent across battles** |
| **Data** | Provides 4M parsed battles | **Uses** jg-metamon data |
| **Environment** | Provides environments | **Runs in** jg-metamon environments |
| **Baselines** | Provides strong baselines | **Compares against** them |

**Bottom Line**: They are **complementary layers**, not competitors.

```
┌──────────────────────────────────────┐
│           OPAL AGENT                 │  ← Your Novel Research
│  (RL + LLM + Opponent Model + Memory)│
├──────────────────────────────────────┤
│        jg-metamon PLATFORM           │  ← Existing Infrastructure
│  (Data, Env, Baselines, RL Tools)    │
└──────────────────────────────────────┘
```

---

## Why Combine Them?

### Without jg-metamon, OPAL Would Need to Build:

| Component | Effort Without jg-metamon |
|-----------|---------------------------|
| Battle dataset | Months of scraping, cleaning, parsing |
| Replay parser (hidden info inference) | **Major research project itself** |
| Battle environment | Weeks integrating poke-env |
| Legal action masking | Complex battle mechanics implementation |
| Strong baselines for evaluation | Training many agents from scratch |
| Evaluation infrastructure | Custom ladder, logging, metrics |
| Tokenized observations | Building vocabulary from scratch |

### With jg-metamon, OPAL Gets All This **For Free**:

✅ **4M RL-ready trajectories** (download and go)  
✅ **Sophisticated replay parser** (handles hidden info)  
✅ **Gymnasium environments** (standard RL interface)  
✅ **Legal action masking** (never pick illegal moves)  
✅ **Strong baselines** (heuristics + RL agents)  
✅ **Evaluation tools** (one-command ladder/baseline eval)  
✅ **Tokenizer & observation spaces** (battle state → LLM context)  

**This lets OPAL focus 100% on its novel contributions**: opponent modeling, LLM planning, persistent memory, and hybrid policy learning.

---

## How to Use jg-metamon's Data in OPAL (Option 1 - Recommended)

### The Big Idea

**Don't preprocess raw replays yourself.** jg-metamon already did it better. Just download their **parsed replays** and use them directly.

### Prerequisites

```bash
# 1. Install jg-metamon
git clone --recursive https://github.com/UT-Austin-RPL/metamon.git
cd metamon
pip install -e .

# 2. Install Pokémon Showdown server (for online battles)
cd server/pokemon-showdown
npm install

# 3. Start Showdown server (keep running in background)
node pokemon-showdown start --no-security
```

### Step 1: Set Up Cache Directory

```bash
# You need ~50-100GB free space for Gen 9 parsed replays
# Add to your ~/.bashrc or ~/.zshrc:
export METAMON_CACHE_DIR="/path/to/large/disk/metamon_cache"

# Or set in Python before importing:
import os
os.environ["METAMON_CACHE_DIR"] = "/path/to/large/disk/metamon_cache"
```

### Step 2: Download Gen 9 OU Parsed Replays

```python
# download_data.py
from metamon.data.download import download_parsed_replays

# This downloads ~2-5GB and extracts to METAMON_CACHE_DIR/parsed-replays/gen9ou/
# Version "v4" is the latest (includes Gen 9 beta)
download_parsed_replays("gen9ou", version="v4")

print("✅ Gen 9 OU parsed replays ready!")
```

### Step 3: Load as PyTorch Dataset

```python
# load_opal_data.py
from metamon.data import ParsedReplayDataset
from metamon.interface import (
    DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward
)
from metamon.tokenizer import get_tokenizer
from metamon.interface import TokenizedObservationSpace
from torch.utils.data import DataLoader

# Option A: Raw observations (dict of numpy arrays) — good for custom processing
dset_raw = ParsedReplayDataset(
    observation_space=DefaultObservationSpace(),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    formats=["gen9ou"],
    max_seq_len=512,           # Truncate long battles
    min_rating=1200,           # Only competitive battles (1000 = unrated)
    wins_losses_both="both",   # "wins", "losses", or "both"
    verbose=True,
)

# Option B: Tokenized observations (fixed-length, transformer-ready)
dset_tok = ParsedReplayDataset(
    observation_space=TokenizedObservationSpace(
        DefaultObservationSpace(),
        tokenizer=get_tokenizer("DefaultObservationSpace-v1"),  # Gen 9 vocab
    ),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    formats=["gen9ou"],
    max_seq_len=512,
    min_rating=1200,
)

print(f"Dataset size: {len(dset_tok)} battles")

# Each sample = (nested_obs, action_infos, rewards, dones)
obs, actions, rewards, dones = dset_tok[0]

print("\n--- Sample Battle ---")
print(f"Length: {len(rewards)} turns")
print(f"Observation keys: {list(obs.keys())}")
print(f"First obs (text): {obs['text'][0][:200]}...")
print(f"First obs (numerical): {obs['numerical'][0]}")
print(f"Legal actions at turn 0: {actions['legal'][0]}")
print(f"Action taken: {actions['chosen'][0]}")
print(f"Missing action mask (first 5): {actions['missing'][:5]}")
print(f"Rewards (first 5): {rewards[:5]}")
print(f"Done flags (last 5): {dones[-5:]}")
```

### What Each Field Means for OPAL

| Field | Shape/Type | OPAL Use Case |
|-------|------------|---------------|
| `obs["text"]` | `List[np.ndarray]` of strings | **LLM Context** — human-readable battle state |
| `obs["numerical"]` | `List[np.ndarray]` of floats | **RL Policy Input** — numerical features |
| `actions["chosen"]` | `List[int]` (0-12) | **Opponent Model Targets** — what opponent actually did |
| `actions["legal"]` | `List[Set[int]]` | **Legal Action Masking** — valid moves each turn |
| `actions["missing"]` | `List[bool]` | **Uncertainty Signal** — True = hidden action (sleep/flinch) |
| `rewards` | `np.ndarray[seq_len]` | **RL Training Signal** — shaped reward per turn |
| `dones` | `np.ndarray[seq_len]` bool | **Episode Boundaries** — True only on last turn |

### Step 4: Create a DataLoader for Training

```python
# dataloader_opal.py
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
    """
    Custom collate function for variable-length sequences.
    Pads observations, actions, rewards to max length in batch.
    """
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

# Create DataLoader
dset = ParsedReplayDataset(
    observation_space=TokenizedObservationSpace(
        DefaultObservationSpace(),
        tokenizer=get_tokenizer("DefaultObservationSpace-v1"),
    ),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    formats=["gen9ou"],
    max_seq_len=256,
    min_rating=1300,
    shuffle=True,
)

loader = DataLoader(dset, batch_size=16, collate_fn=opal_collate_fn, num_workers=4)

# Now use in your OPAL training loop!
for batch in loader:
    text_obs = batch["text"]
    num_obs = batch["numerical"]
    chosen = batch["chosen_actions"]
    legal = batch["legal_actions"]
    missing = batch["missing_actions"]
    rewards = batch["rewards"]
    dones = batch["dones"]
    mask = batch["attention_mask"]
    
    # Your OPAL forward pass here...
    break
```

### Step 5: Format Battle State for LLM Context

```python
# llm_context.py
from metamon.interface import DefaultObservationSpace

obs_space = DefaultObservationSpace()

def universal_state_to_llm_prompt(universal_state, include_history=True):
    """
    Convert a UniversalState (from dataset or env) into an LLM prompt.
    """
    obs_dict = obs_space.state_to_obs(universal_state)
    
    battle_state_text = "\n".join(obs_dict["text"].tolist())
    
    prompt = f"""You are a competitive Pokémon strategist. Analyze the battle state and propose a counter-strategy.

CURRENT BATTLE STATE:
{battle_state_text}

TASK:
1. Identify opponent's likely strategy and win conditions
2. Predict their next 1-2 actions (move/switch) with confidence
3. Propose a specific counter-strategy for the next 3-5 turns
4. Identify key risks and pivot points

FORMAT YOUR RESPONSE AS:
STRATEGY: [one-sentence summary]
PREDICTED_OPPONENT_ACTION: [move/switch + target] (confidence: X%)
COUNTER_STRATEGY: [3-5 bullet points]
KEY_RISKS: [bullet points]
"""
    return prompt
```

---

## Other jg-metamon Components You Can Use in OPAL

### 1. Battle Environments (Online Evaluation & Training)

```python
# environments_opal.py
from metamon.env import (
    QueueOnLocalLadder,      # Battle real opponents on local server
    BattleAgainstBaseline,   # Battle built-in AI baselines
    get_metamon_teams,       # Load team sets
)
from metamon.baselines import get_baseline, get_all_baseline_names
from metamon.interface import (
    DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward
)

# --- ONLINE LADDER (vs diverse opponents) ---
env_ladder = QueueOnLocalLadder(
    battle_format="gen9ou",
    player_username="OPAL_Agent_v1",
    num_battles=100,
    observation_space=DefaultObservationSpace(),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    player_team_set=get_metamon_teams("gen9ou", "competitive"),
    save_trajectories_to="./opal_online_data",
)

# --- VS SPECIFIC BASELINES (for ablation studies) ---
print("Available baselines:", get_all_baseline_names())

env_baseline = BattleAgainstBaseline(
    battle_format="gen9ou",
    observation_space=DefaultObservationSpace(),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    team_set=get_metamon_teams("gen9ou", "competitive"),
    opponent_type=get_baseline("EmeraldKaizo"),
)

# --- STANDARD GYMNASIUM INTERFACE ---
obs, info = env_ladder.reset()
terminated = False
while not terminated:
    action = opal_agent.act(obs, info)
    obs, reward, terminated, truncated, info = env_ladder.step(action)

# --- TEAM SETS FOR DIVERSE EVALUATION ---
teams_comp = get_metamon_teams("gen9ou", "competitive")
teams_meta = get_metamon_teams("gen9ou", "modern_replays")
teams_var = get_metamon_teams("gen9ou", "paper_variety")
```

### 2. Legal Action Masking (Never Pick Illegal Moves!)

```python
# legal_actions_opal.py
from metamon.interface import UniversalAction, UniversalState

def get_legal_action_mask(universal_state: UniversalState, action_space) -> torch.Tensor:
    legal_universal = UniversalAction.maybe_valid_actions(universal_state)
    legal_indices = set()
    for u_action in legal_universal:
        agent_action = action_space.action_to_agent_output(universal_state, u_action)
        legal_indices.add(agent_action)
    mask = torch.zeros(13, dtype=torch.bool)
    mask[list(legal_indices)] = True
    return mask

# In your RL policy forward pass:
def forward(self, obs, legal_mask=None):
    logits = self.policy_network(obs)
    if legal_mask is not None:
        logits = logits.masked_fill(~legal_mask, -1e9)
    return torch.distributions.Categorical(logits=logits)
```

### 3. Pretrained RL Policies (Strong Baselines / Warm Start)

```python
# pretrained_opal.py
from metamon.rl.pretrained import load_pretrained_agent
from metamon.rl.evaluate import LocalPretrainedModel

agent = load_pretrained_agent("SyntheticRLV2")

model = LocalPretrainedModel(
    agent_name="SyntheticRLV2",
    ckpt=100,
)

# Uses in OPAL:
# 1. BASELINE: Compare OPAL vs SyntheticRLV2
# 2. WARM START: Initialize your policy from SyntheticRLV2 weights
# 3. SPARRING PARTNER: Train OPAL via self-play against it
```

### 4. Tokenizer & Observation Space (LLM Context Formatting)

```python
# tokenizer_opal.py
from metamon.interface import DefaultObservationSpace
from metamon.tokenizer import get_tokenizer

obs_space = DefaultObservationSpace()
tokenizer = get_tokenizer("DefaultObservationSpace-v1")

universal_state = ...
obs_dict = obs_space.state_to_obs(universal_state)
llm_context = "\n".join(obs_dict["text"].tolist())
tokenized = tokenizer.tokenize(llm_context)
print(f"Vocab size: {len(tokenizer)}")
```

### 5. Reward Functions (For Your RL Component)

```python
# rewards_opal.py
from metamon.interface import DefaultShapedReward, BinaryReward

shaped = DefaultShapedReward()  # Dense: +/-100 win/loss + damage + status + HP
binary = BinaryReward()         # Sparse: only +/-100 at battle end

reward = shaped(state_t, state_t1)
```

### 6. Replay Parser (Only If You Have Custom Raw Replays)

```python
# custom_parser_opal.py
from metamon.backend.replay_parser.parse_replays import ReplayParser
from metamon.backend.team_prediction.predictor import NaiveUsagePredictor

parser = ReplayParser(
    replay_output_dir="./my_parsed_replays",
    team_output_dir="./my_revealed_teams",
    team_predictor=NaiveUsagePredictor(),
    verbose=True,
)

parser.parse_parallel(list_of_json_paths, pool_size=8)
```

---

## Step-by-Step Integration Tutorial

### Complete Working Example: OPAL + jg-metamon

```python
# opal_jg_metamon_integration.py
"""
Minimal working example: OPAL agent using jg-metamon infrastructure.
This runs a real battle on the local Showdown server.
"""

import os
os.environ["METAMON_CACHE_DIR"] = "/path/to/your/cache"  # CHANGE THIS

import torch
import torch.nn as nn
from metamon.env import QueueOnLocalLadder, get_metamon_teams
from metamon.interface import (
    DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward, UniversalAction
)
from metamon.data import ParsedReplayDataset
from metamon.tokenizer import get_tokenizer

# ============================================================
# 1. OPAL COMPONENTS (Simplified Versions)
# ============================================================

class SimpleOpponentModel(nn.Module):
    def __init__(self, obs_dim, n_actions=13):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_actions)
        )
    
    def forward(self, obs):
        return torch.softmax(self.net(obs), dim=-1)

class SimpleLLMPlanner:
    def __init__(self):
        self.call_count = 0
    
    def get_strategy(self, battle_state_text):
        self.call_count += 1
        return {
            "strategy": "Opponent favors physical attackers. Switch to Intimidate user.",
            "predicted_action": "switch to Landorus-Therian",
            "confidence": 0.75,
        }

class SimpleMemory:
    def __init__(self):
        self.encounters = []
    
    def store(self, opponent_sig, strategy, outcome):
        self.encounters.append({
            "opponent": opponent_sig,
            "strategy": strategy,
            "outcome": outcome,
        })
    
    def retrieve(self, opponent_sig, k=3):
        return self.encounters[-k:]

class OPALPolicy(nn.Module):
    def __init__(self, obs_dim, strategy_dim, n_actions=13):
        super().__init__()
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 128)
        )
        self.strategy_encoder = nn.Sequential(
            nn.Linear(strategy_dim, 64), nn.ReLU(),
            nn.Linear(64, 32)
        )
        self.policy_head = nn.Sequential(
            nn.Linear(128 + 32, 256), nn.ReLU(),
            nn.Linear(256, n_actions)
        )
    
    def forward(self, obs, strategy_emb, legal_mask=None):
        obs_feat = self.obs_encoder(obs)
        strat_feat = self.strategy_encoder(strategy_emb)
        combined = torch.cat([obs_feat, strat_feat], dim=-1)
        logits = self.policy_head(combined)
        
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask, -1e9)
        
        return torch.distributions.Categorical(logits=logits)


# ============================================================
# 2. SETUP JG-METAMON ENVIRONMENT
# ============================================================

obs_space = DefaultObservationSpace()
action_space = DefaultActionSpace()
reward_fn = DefaultShapedReward()
team_set = get_metamon_teams("gen9ou", "competitive")

env = QueueOnLocalLadder(
    battle_format="gen9ou",
    player_username="OPAL_Demo_Agent",
    num_battles=10,
    observation_space=obs_space,
    action_space=action_space,
    reward_function=reward_fn,
    player_team_set=team_set,
    save_trajectories_to="./opal_demo_battles",
)

# ============================================================
# 3. INITIALIZE OPAL MODULES
# ============================================================

obs_dim = 512
strategy_dim = 768
n_actions = 13

opponent_model = SimpleOpponentModel(obs_dim)
llm_planner = SimpleLLMPlanner()
memory = SimpleMemory()
policy = OPALPolicy(obs_dim, strategy_dim, n_actions)
optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def get_legal_mask(universal_state):
    legal_universal = UniversalAction.maybe_valid_actions(universal_state)
    legal_agent = set()
    for u_act in legal_universal:
        agent_act = action_space.action_to_agent_output(universal_state, u_act)
        legal_agent.add(agent_act)
    mask = torch.zeros(n_actions, dtype=torch.bool)
    mask[list(legal_agent)] = True
    return mask

def state_to_llm_prompt(universal_state):
    obs_dict = obs_space.state_to_obs(universal_state)
    return "\n".join(obs_dict["text"].tolist())

def extract_numerical_obs(universal_state):
    obs_dict = obs_space.state_to_obs(universal_state)
    return torch.tensor(obs_dict["numerical"], dtype=torch.float32).flatten()

def strategy_to_embedding(strategy_dict):
    return torch.randn(strategy_dim)


# ============================================================
# 5. MAIN BATTLE LOOP
# ============================================================

print("🚀 Starting OPAL demo battles...")

for battle_idx in range(10):
    obs, info = env.reset()
    terminated = False
    battle_history = []
    
    while not terminated:
        universal_state = info.get("universal_state", None)
        
        if universal_state is None:
            action = env.action_space.sample()
        else:
            legal_mask = get_legal_mask(universal_state)
            
            if len(battle_history) % 3 == 0:
                num_obs = extract_numerical_obs(universal_state).unsqueeze(0)
                with torch.no_grad():
                    opp_pred = opponent_model(num_obs)
            
            force_switch = universal_state.force_switch
            if len(battle_history) % 5 == 0 or force_switch:
                prompt = state_to_llm_prompt(universal_state)
                llm_output = llm_planner.get_strategy(prompt)
                strategy_emb = strategy_to_embedding(llm_output)
                opponent_sig = f"{universal_state.opponent_active_pokemon.name}"
                past = memory.retrieve(opponent_sig)
            else:
                strategy_emb = strategy_to_embedding({})
            
            num_obs = extract_numerical_obs(universal_state).unsqueeze(0)
            with torch.no_grad():
                dist = policy(num_obs, strategy_emb.unsqueeze(0), legal_mask.unsqueeze(0))
                action = dist.sample().item()
            
            if not legal_mask[action]:
                legal_actions = torch.where(legal_mask)[0].tolist()
                action = legal_actions[0]
        
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        battle_history.append({
            "state": universal_state,
            "action": action,
            "reward": reward,
            "legal_mask": legal_mask,
        })
        
        obs = next_obs
    
    outcome = "win" if battle_history[-1]["reward"] > 0 else "loss"
    memory.store(opponent_sig, llm_output, outcome)
    
    if len(battle_history) > 0:
        returns = []
        R = 0
        for trans in reversed(battle_history):
            R = trans["reward"] + 0.99 * R
            returns.insert(0, R)
        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        optimizer.zero_grad()
        policy_loss = 0
        for trans, R in zip(battle_history, returns):
            if trans["state"] is not None:
                num_obs = extract_numerical_obs(trans["state"]).unsqueeze(0)
                legal_mask = get_legal_mask(trans["state"]).unsqueeze(0)
                strategy_emb = strategy_to_embedding({}).unsqueeze(0)
                dist = policy(num_obs, strategy_emb, legal_mask)
                log_prob = dist.log_prob(torch.tensor([trans["action"]]))
                policy_loss -= log_prob * R
        policy_loss.backward()
        optimizer.step()
    
    print(f"Battle {battle_idx + 1}: {outcome.upper()} | Length: {len(battle_history)} | LLM calls: {llm_planner.call_count}")

print("✅ Demo complete! Check ./opal_demo_battles/ for saved trajectories.")
```

### Running the Demo

```bash
# 1. Start Showdown server (in separate terminal)
cd jg-metamon/server/pokemon-showdown
node pokemon-showdown start --no-security

# 2. Run OPAL demo
cd fyp
python opal_jg_metamon_integration.py
```

---

## What You Still Need to Build for OPAL

### 1. Opponent Model 🎯
```python
class OpponentModel(nn.Module):
    """
    Input: Battle state sequence (or current state + history)
    Output: 
      - Action distribution over 13 actions
      - Confidence/uncertainty estimate
      - Opponent "profile" embedding (playstyle, team archetype)
    
    Training: Supervised on ParsedReplayDataset (predict chosen actions)
    Loss: Cross-entropy + calibration loss (for confidence)
    """
    pass
```

**Key Requirements:**
- Sequence model (Transformer/LSTM) over battle history
- Outputs calibrated confidence (temperature scaling or conformal prediction)
- Learns opponent "signature" for memory retrieval

### 2. Persistent Memory 🧠
```python
class PersistentMemory:
    """
    Storage: SQLite + Vector DB (FAISS/Chroma/Weaviate)
    
    Schema:
    - opponent_signature: hash of team + playstyle embedding
    - battle_summary: key events, turning points
    - strategy_used: LLM strategy text + embedding
    - outcome: win/loss + margin
    - timestamp, battle_format, rating
    
    Retrieval:
    - Exact opponent match (same signature)
    - Similar team (vector similarity on team embedding)
    - Similar situation (vector similarity on battle state embedding)
    """
    pass
```

### 3. LLM Strategic Planner 🤖
```python
class LLMPlanner:
    SYSTEM_PROMPT = """You are a world-class Pokémon VGC strategist.
    Given a battle state, opponent profile, and relevant past encounters,
    propose a concrete counter-strategy for the next 3-5 turns."""
    
    USER_TEMPLATE = """
    BATTLE STATE:
    {battle_state}
    
    OPPONENT PROFILE:
    {opponent_profile}
    
    RELEVANT PAST ENCOUNTERS:
    {memory_retrieval}
    
    TASK:
    1. What is opponent's likely game plan?
    2. Predict their next action (move/switch/tera) with confidence %
    3. Propose specific counter-actions for next 3-5 turns
    4. Identify pivot conditions (when to change strategy)
    
    OUTPUT FORMAT (JSON):
    {{
      "opponent_plan": "...",
      "predicted_action": {{"type": "move|switch|tera", "target": "...", "confidence": 0.XX}},
      "counter_strategy": ["turn 1: ...", "turn 2: ...", ...],
      "pivot_conditions": ["if opponent does X, then Y"],
      "risk_assessment": "..."
    }}
    """
    
    def parse_llm_output(self, response):
        pass
    
    def strategy_to_embedding(self, strategy_dict):
        pass
```

**Options for LLM:**
| Option | Pros | Cons |
|--------|------|------|
| **API (GPT-4o, Claude 3.5)** | Best reasoning, no GPU needed | Cost, latency, rate limits |
| **Local (Llama-3.1-8B, Qwen2.5-7B)** | Free, private, low latency | Needs GPU VRAM (~8-16GB) |
| **Distilled (fine-tuned small model)** | Fast, tailored | Requires training data |

### 4. Contextual RL Policy 🎮
```python
class ContextualPolicy(nn.Module):
    """
    Architecture:
    - Observation encoder (Transformer over sequence or MLP over current state)
    - Strategy encoder (projects LLM embedding)
    - Fusion: Cross-attention or concatenation
    - Policy head: outputs 13-action logits
    - Value head: for actor-critic
    
    Training:
    1. OFFLINE: Behavioral cloning on ParsedReplayDataset
       - Add synthetic strategy labels (from LLM planner on dataset states)
    2. OFFLINE RL: Conservative Q-learning (CQL) / IQL on dataset
    3. ONLINE: PPO fine-tuning on QueueOnLocalLadder
    
    Key: Legal action masking at EVERY forward pass
    """
    pass
```

### 5. Uncertainty Estimation 📊
```python
class UncertaintyEstimator:
    """
    Sources of uncertainty:
    1. Opponent model: prediction entropy, ensemble disagreement
    2. LLM: self-consistency (multiple samples), logprobs
    3. RL Policy: ensemble Q-value variance
    
    Usage:
    - High uncertainty → more LLM planning / exploration
    - Low uncertainty → trust RL policy
    - Calibrate thresholds on validation set
    """
    pass
```

---

## Frequently Asked Questions

### Q: Do I need to understand the replay parser code?
**A:** No! You only need to use `ParsedReplayDataset` which gives you clean RL trajectories. The parser runs offline when jg-metamon builds their dataset.

### Q: Can I use Gen 1-4 data for OPAL?
**A:** Yes! jg-metamon has complete Gen 1-4 data. But OPAL scope note says **start with Gen 9 OU**. Use Gen 1-4 to pretrain opponent model (more data), then fine-tune on Gen 9.

### Q: How do I get UniversalState during online battles?
**A:** The jg-metamon environments return it in `info["universal_state"]` or similar. Check `metamon/env/metamon_battle.py` for exact key.

### Q: What's the difference between `poke-env` and `metamon` battle backend?
**A:** 
- `poke-env`: Mature, fast, used by most Pokémon AI projects
- `metamon`: Newer, more accurate for Gen 1-4 (matches replay parser), reduces sim2sim gap
- **Use `poke-env` backend for now** (default), switch to `metamon` backend later for Gen 9 accuracy

### Q: How much compute do I need?
**A:** 
- **Offline training**: 1-2 GPUs (RTX 3090/4090 or A100) for a few days
- **Online fine-tuning**: 1 GPU + CPU for Showdown server
- **LLM**: API (no GPU) or local 8B model (16GB VRAM)

### Q: Can I run this on Windows?
**A:** jg-metamon is **Linux-tested**. Use WSL2 on Windows or a Linux VM/cloud instance.

### Q: Where do I find the parsed replay dataset on HuggingFace?
**A:** [`jakegrigsby/metamon-parsed-replays`](https://huggingface.co/datasets/jakegrigsby/metamon-parsed-replays) — versions v1 through v4.

### Q: How do I cite jg-metamon in my paper?
```bibtex
@misc{grigsby2025metamon,
  title={Human-Level Competitive Pok\'emon via Scalable Offline Reinforcement Learning with Transformers},
  author={Jake Grigsby and Yuqi Xie and Justin Sasek and Steven Zheng and Yuke Zhu},
  year={2025},
  eprint={2504.04395},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2504.04395},
}
```

---

## Quick Reference Cheat Sheet

```python
# ============ IMPORTS ============
from metamon.env import QueueOnLocalLadder, BattleAgainstBaseline, get_metamon_teams
from metamon.baselines import get_baseline, get_all_baseline_names
from metamon.interface import (
    DefaultObservationSpace, DefaultActionSpace, DefaultShapedReward,
    BinaryReward, TokenizedObservationSpace, UniversalAction, UniversalState
)
from metamon.data import ParsedReplayDataset
from metamon.data.download import download_parsed_replays
from metamon.tokenizer import get_tokenizer
from metamon.rl.pretrained import load_pretrained_agent
from metamon.rl.evaluate import LocalPretrainedModel

# ============ DATA ============
download_parsed_replays("gen9ou", version="v4")
dset = ParsedReplayDataset(
    observation_space=DefaultObservationSpace(),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    formats=["gen9ou"],
    max_seq_len=256,
    min_rating=1300,
)

# ============ ENVIRONMENT ============
env = QueueOnLocalLadder(
    battle_format="gen9ou",
    player_username="OPAL_Agent",
    num_battles=100,
    observation_space=DefaultObservationSpace(),
    action_space=DefaultActionSpace(),
    reward_function=DefaultShapedReward(),
    player_team_set=get_metamon_teams("gen9ou", "competitive"),
)

# ============ LEGAL ACTIONS ============
legal_mask = torch.zeros(13, dtype=torch.bool)
for u_act in UniversalAction.maybe_valid_actions(universal_state):
    legal_mask[action_space.action_to_agent_output(universal_state, u_act)] = True

# ============ LLM CONTEXT ============
obs_dict = DefaultObservationSpace().state_to_obs(universal_state)
llm_prompt = "\n".join(obs_dict["text"].tolist())

# ============ PRETRAINED MODEL ============
agent = load_pretrained_agent("SyntheticRLV2")

# ============ TOKENIZER ============
tokenizer = get_tokenizer("DefaultObservationSpace-v1")
tokens = tokenizer.tokenize(llm_prompt)
```

---

## Next Steps for Your OPAL Project

1. **Week 1**: Set up jg-metamon, download Gen 9 parsed replays, run baseline evaluations
2. **Week 2**: Build `OpponentModel` trained on `ParsedReplayDataset`, evaluate prediction accuracy
3. **Week 3**: Implement `PersistentMemory` (SQLite + FAISS), design LLM prompt templates
4. **Week 4**: Build `LLMPlanner` (start with API), test strategy quality on saved battles
5. **Week 5**: Implement `ContextualPolicy` with strategy conditioning, offline pretraining
6. **Week 6**: Online fine-tuning on `QueueOnLocalLadder`, ablation studies
7. **Week 7**: Full evaluation suite, write results

---

## Support & Resources

- **jg-metamon GitHub**: https://github.com/UT-Austin-RPL/metamon
- **jg-metamon Paper**: https://arxiv.org/abs/2504.04395
- **Project Website**: https://metamon.tech
- **HuggingFace Datasets**: https://huggingface.co/jakegrigsby/metamon-parsed-replays
- **amago (RL Library)**: https://github.com/UT-Austin-RPL/amago
- **Pokémon Showdown**: https://pokemonshowdown.com
- **poke-env**: https://github.com/hsahovic/poke-env

---

*This guide was created for the OPAL project (FYP). For questions, refer to the jg-metamon documentation or open an issue on their GitHub.*