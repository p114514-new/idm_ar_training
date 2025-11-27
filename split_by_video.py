# split_by_video.py
import os
import glob
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

def build_video_index(dataset_configs):
    """
    Returns a list of dicts:
    {
      'video_path': Path,
      'json_path': Path,
      'actions': {frame_idx(str): {...}}
    }
    """
    videos = []
    for config_idx, config in enumerate(dataset_configs):
        metadata_dir   = config["metadata_dir"]
        video_root_dir = Path(config["video_root_dir"])

        json_files = glob.iglob(os.path.join(metadata_dir, "**", "*.json"), recursive=True)

        for file_path in json_files:
            with open(file_path, "r") as f:
                data = json.load(f)
            if "actions" not in data:
                continue

            json_path = Path(file_path)
            parent_dir_name = json_path.parent.name
            file_stem = json_path.stem
            video_path = video_root_dir / parent_dir_name / f"{file_stem}.mp4"
            if not video_path.exists():
                continue

            videos.append({
                "video_path": str(video_path),
                "json_path": str(json_path),
                "actions": data["actions"],
            })
    return videos

def split_videos(videos, val_ratio=0.015, test_ratio=0.015, seed=42):
    # first split test
    train_val, test = train_test_split(
        videos, test_size=test_ratio, random_state=seed
    )
    # then split val from remaining
    val_size_adj = val_ratio / (1.0 - test_ratio)
    train, val = train_test_split(
        train_val, test_size=val_size_adj, random_state=seed
    )
    return train, val, test
