"""Checkpoint saving with the Hugging Face Hub as the primary persistent store.

Per project requirements: checkpoints during training are saved frequently and
pushed to a Hugging Face Hub model repo, not just kept locally or on Drive.
Google Drive is a secondary backup for the local checkpoint directory only.
"""

import os
from pathlib import Path

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    local_dir: str,
    extra_state: dict | None = None,
) -> Path:
    """Save a local checkpoint. Always called before attempting the Hub push,
    so training can resume even if the upload fails or is rate-limited."""
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = local_dir / f"step_{step:08d}.pt"
    state = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if extra_state:
        state.update(extra_state)
    torch.save(state, ckpt_path)
    return ckpt_path


def push_checkpoint_to_hub(ckpt_path: Path, hub_repo_id: str, path_in_repo: str | None = None) -> None:
    """Push a single checkpoint file to a Hugging Face Hub model repo.

    Requires prior authentication (`huggingface-cli login` or HF_TOKEN env var).
    Creates the repo if it does not exist. Failures are caught and logged rather
    than raised, so a Hub/network issue never kills a training run — the local
    checkpoint in `save_checkpoint`'s `local_dir` remains the fallback.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        api.create_repo(hub_repo_id, repo_type="model", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=path_in_repo or ckpt_path.name,
            repo_id=hub_repo_id,
            repo_type="model",
        )
    except Exception as e:  # noqa: BLE001 — intentionally broad: never fail training on upload error
        print(f"[checkpointing] WARNING: push to hub repo '{hub_repo_id}' failed: {e}")


def load_latest_checkpoint_from_hub(hub_repo_id: str, local_dir: str) -> Path | None:
    """Download the latest (lexicographically last) checkpoint file from a Hub repo,
    for resuming an interrupted run. Returns None if the repo has no checkpoints."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    try:
        files = [f for f in api.list_repo_files(hub_repo_id, repo_type="model") if f.endswith(".pt")]
    except Exception as e:  # noqa: BLE001
        print(f"[checkpointing] WARNING: could not list files in '{hub_repo_id}': {e}")
        return None

    if not files:
        return None

    latest = sorted(files)[-1]
    local_path = hf_hub_download(hub_repo_id, latest, repo_type="model", local_dir=local_dir)
    return Path(local_path)


def hub_repo_id_for(hub_repo_prefix: str, variant_name: str) -> str:
    """Build the per-variant Hub repo id, e.g. prefix='me/moe', name='dense' -> 'me/moe-dense'."""
    return f"{hub_repo_prefix}-{variant_name}"
