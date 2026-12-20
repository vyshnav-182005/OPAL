#!/usr/bin/env python
"""
Diagnostic script for OPAL project to understand why 345,000 downloaded files 
result in only 23,594 loaded battles.
"""

import os
import sys
import json
from datetime import datetime
from collections import defaultdict

# Allow any poke-env version
os.environ["METAMON_ALLOW_ANY_POKE_ENV"] = "True"

# Add the project paths (WSL paths)
sys.path.insert(0, "/mnt/c/Users/vyshn/Projects/OPAL")
sys.path.insert(0, "/mnt/c/Users/vyshn/Projects/OPAL/jg-metamon")

# Set METAMON_CACHE_DIR (WSL path)
os.environ["METAMON_CACHE_DIR"] = "/mnt/c/Users/vyshn/Projects/OPAL/metamon_cache"

import metamon
from metamon.data.parsed_replay_dset import ParsedReplayDataset
from metamon.interface import (
    DefaultShapedReward,
    get_observation_space,
    TokenizedObservationSpace,
    DefaultActionSpace,
)
from metamon.tokenizer import get_tokenizer


def count_files_in_directory(directory):
    """Count .json and .json.lz4 files in a directory recursively."""
    count = 0
    formats = defaultdict(int)
    for root, dirs, files in os.walk(directory):
        for f in files:
            if f.endswith(".json") or f.endswith(".json.lz4"):
                count += 1
                # Extract format from path
                rel_path = os.path.relpath(root, directory)
                if rel_path != ".":
                    formats[rel_path] += 1
    return count, formats


def inspect_parsed_replay_dataset_source():
    """Print key parts of the ParsedReplayDataset source for inspection."""
    print("=" * 80)
    print("PARSER REPLAY DATASET SOURCE INSPECTION")
    print("=" * 80)
    
    # Read the source file
    source_path = "/mnt/c/Users/vyshn/Projects/OPAL/jg-metamon/metamon/data/parsed_replay_dset.py"
    with open(source_path, "r") as f:
        source = f.read()
    
    print("\n1. FILE DISCOVERY (refresh_files method):")
    print("-" * 40)
    # Find refresh_files method
    start = source.find("def refresh_files")
    if start != -1:
        end = source.find("def ", start + 1)
        if end == -1:
            end = start + 3000
        print(source[start:end])
    
    print("\n2. VERSION SELECTION (download_parsed_replays):")
    print("-" * 40)
    download_path = "/mnt/c/Users/vyshn/Projects/OPAL/jg-metamon/metamon/data/download.py"
    with open(download_path, "r") as f:
        download_source = f.read()
    start = download_source.find("def download_parsed_replays")
    if start != -1:
        end = download_source.find("def ", start + 1)
        if end == -1:
            end = start + 2000
        print(download_source[start:end])
    
    print("\n3. FILTERING LOGIC (in refresh_files):")
    print("-" * 40)
    # The filtering logic is in the loop
    start = source.find("for format in self.formats:")
    if start != -1:
        end = source.find("if self.shuffle:", start)
        if end == -1:
            end = start + 2000
        print(source[start:end])
    
    print("\n4. RATING PARSING (_rating_to_int):")
    print("-" * 40)
    start = source.find("def _rating_to_int")
    if start != -1:
        end = source.find("def ", start + 1)
        if end == -1:
            end = start + 500
        print(source[start:end])
    
    print("\n5. DATE PARSING (parse_battle_date):")
    print("-" * 40)
    start = source.find("def parse_battle_date")
    if start != -1:
        end = source.find("def ", start + 1)
        if end == -1:
            end = start + 500
        print(source[start:end])


def test_dataset_loading(min_rating=None, max_rating=None, dset_root=None, formats=None):
    """Test loading dataset with specific rating filters."""
    print(f"\n{'='*80}")
    print(f"TESTING DATASET LOADING")
    print(f"  min_rating={min_rating}, max_rating={max_rating}")
    print(f"  dset_root={dset_root}")
    print(f"  formats={formats}")
    print(f"{'='*80}")
    
    try:
        dset = ParsedReplayDataset(
            observation_space=TokenizedObservationSpace(
                get_observation_space("DefaultObservationSpace"),
                tokenizer=get_tokenizer("DefaultObservationSpace-v1"),
            ),
            action_space=DefaultActionSpace(),
            reward_function=DefaultShapedReward(),
            dset_root=dset_root,
            formats=formats,
            min_rating=min_rating,
            max_rating=max_rating,
            verbose=True,
        )
        count = len(dset)
        print(f"  >>> Loaded {count} battles")
        return count
    except Exception as e:
        print(f"  >>> ERROR: {e}")
        return None


def main():
    print("=" * 80)
    print("OPAL PROJECT DIAGNOSTIC TESTS")
    print("=" * 80)
    print(f"METAMON_CACHE_DIR: {os.environ.get('METAMON_CACHE_DIR')}")
    print(f"SUPPORTED_BATTLE_FORMATS: {metamon.SUPPORTED_BATTLE_FORMATS}")
    
    # Test 1: Count parsed replay files across all formats
    print("\n" + "=" * 80)
    print("TEST 1: COUNT PARSED REPLAY FILES ACROSS ALL FORMATS")
    print("=" * 80)
    
    cache_parsed_replays = os.path.join(os.environ["METAMON_CACHE_DIR"], "parsed-replays")
    project_parsed_replays = "/mnt/c/Users/vyshn/Projects/OPAL/parsed-replays"
    
    print(f"\nCache directory: {cache_parsed_replays}")
    if os.path.exists(cache_parsed_replays):
        total_count, format_counts = count_files_in_directory(cache_parsed_replays)
        print(f"  Total .json/.json.lz4 files: {total_count}")
        for fmt, count in sorted(format_counts.items()):
            print(f"    {fmt}: {count}")
    else:
        print("  Directory does not exist")
    
    print(f"\nProject directory: {project_parsed_replays}")
    if os.path.exists(project_parsed_replays):
        total_count, format_counts = count_files_in_directory(project_parsed_replays)
        print(f"  Total .json/.json.lz4 files: {total_count}")
        for fmt, count in sorted(format_counts.items()):
            print(f"    {fmt}: {count}")
    else:
        print("  Directory does not exist")
    
    # Test 2: Count files specifically inside parsed-replays/gen4ou
    print("\n" + "=" * 80)
    print("TEST 2: COUNT FILES IN parsed-replays/gen4ou")
    print("=" * 80)
    
    cache_gen4ou = os.path.join(cache_parsed_replays, "gen4ou")
    project_gen4ou = os.path.join(project_parsed_replays, "gen4ou")
    
    print(f"\nCache gen4ou: {cache_gen4ou}")
    if os.path.exists(cache_gen4ou):
        count = sum(1 for f in os.listdir(cache_gen4ou) if f.endswith(".json") or f.endswith(".json.lz4"))
        print(f"  Files: {count}")
        
        # Show sample filenames
        files = [f for f in os.listdir(cache_gen4ou) if f.endswith(".json") or f.endswith(".json.lz4")]
        print(f"  Sample filenames (first 5):")
        for f in files[:5]:
            print(f"    {f}")
    else:
        print("  Directory does not exist")
    
    print(f"\nProject gen4ou: {project_gen4ou}")
    if os.path.exists(project_gen4ou):
        count = sum(1 for f in os.listdir(project_gen4ou) if f.endswith(".json") or f.endswith(".json.lz4"))
        print(f"  Files: {count}")
        
        # Show sample filenames
        files = [f for f in os.listdir(project_gen4ou) if f.endswith(".json") or f.endswith(".json.lz4")]
        print(f"  Sample filenames (first 5):")
        for f in files[:5]:
            print(f"    {f}")
    else:
        print("  Directory does not exist")
    
    # Test 3: Inspect ParsedReplayDataset source
    inspect_parsed_replay_dataset_source()
    
    # Test 4: Compare loaded Gen4OU dataset sizes with different min_ratings
    print("\n" + "=" * 80)
    print("TEST 4: COMPARE LOADED GEN4OU DATASET SIZES WITH DIFFERENT MIN_RATINGS")
    print("=" * 80)
    
    # Test with cache directory (345k files) - need to point to parsed-replays subdir
    cache_parsed_replays_dir = os.path.join(os.environ["METAMON_CACHE_DIR"], "parsed-replays")
    print("\n--- Using CACHE/parsed-replays directory (345k files) ---")
    for min_rating in [0, 1000, 1300, 1500]:
        test_dataset_loading(
            min_rating=min_rating,
            max_rating=None,
            dset_root=cache_parsed_replays_dir,
            formats=["gen4ou"]
        )
    
    # Test with project directory (23k files)
    project_parsed_replays_dir = "/mnt/c/Users/vyshn/Projects/OPAL/parsed-replays"
    print("\n--- Using PROJECT/parsed-replays directory (23k files) ---")
    for min_rating in [0, 1000, 1300, 1500]:
        test_dataset_loading(
            min_rating=min_rating,
            max_rating=None,
            dset_root=project_parsed_replays_dir,
            formats=["gen4ou"]
        )
    
    # Also test with no rating filter on cache directory
    print("\n--- Using CACHE/parsed-replays directory, no rating filter ---")
    test_dataset_loading(
        min_rating=None,
        max_rating=None,
        dset_root=cache_parsed_replays_dir,
        formats=["gen4ou"]
    )
    
    print("\n" + "=" * 80)
    print("DIAGNOSTICS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()