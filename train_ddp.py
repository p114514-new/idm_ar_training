# train_ddp.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm.auto import tqdm

from transformers import get_cosine_schedule_with_warmup, AutoProcessor

from model_setup import load_model_and_tokenizer
from split_by_video import build_video_index, split_videos
from dataset import VideoActionChunkDataset, internvl_collate_fn

def setup_dist():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup_dist():
    dist.destroy_process_group()

def main():
    local_rank = setup_dist()
    world_size = dist.get_world_size()
    is_main = local_rank == 0

    # 1. Load model & tokenizer
    device = torch.device(f"cuda:{local_rank}")
    model, tokenizer = load_model_and_tokenizer(device=device)
    processor = AutoProcessor.from_pretrained("OpenGVLab/InternVL3-1B", trust_remote_code=True)

    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    lm_vocab_size = model.module.language_model.config.vocab_size if hasattr(model, "module") else model.language_model.config.vocab_size

    # 2. Build dataset + splits
    dataset_configs = [
        {
            'metadata_dir':'/media/sata3/swx/code__s/mc_action_extract/split_video_outputs_new/split_metadata_269_test',
            'video_root_dir':'/media/sata3/swx/code__s/mc_action_extract/split_video_outputs_new/split_video_269',
            'name':'dataset_269_test'
        },
        {
            'metadata_dir':'/media/sata3/swx/code__s/mc_action_extract/split_video_outputs_new/split_metadata_2003_test',
            'video_root_dir':'/media/sata3/swx/code__s/mc_action_extract/split_video_outputs_new/split_video_2003',
            'name':'dataset_2003_test'
        }
    ]
    if is_main:
        print("Indexing videos...")

    videos = build_video_index(dataset_configs)
    train_videos, val_videos, test_videos = split_videos(videos, val_ratio=0.015, test_ratio=0.015)

    if is_main:
        print(f"Train videos: {len(train_videos)}, Val: {len(val_videos)}, Test: {len(test_videos)}")

    train_dataset = VideoActionChunkDataset(
        train_videos,
        tokenizer=tokenizer,
        processor=processor,
        max_length=4096,
        frame_interval=1,
        chunk_len_frames=32,
        chunk_stride_frames=16,
        image_size=448,
    )

    val_dataset = VideoActionChunkDataset(
        val_videos,
        tokenizer=tokenizer,
        processor=processor,
        max_length=4096,
    )

    train_sampler = DistributedSampler(train_dataset)
    val_sampler   = DistributedSampler(val_dataset, shuffle=False)

    BATCH_SIZE = 1

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,  # adjust depending on memory & H100s; maybe bigger with grad_accum
        sampler=train_sampler,
        num_workers=8,
        pin_memory=True,
        collate_fn=internvl_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        sampler=val_sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=internvl_collate_fn,
    )

    # 3. Optimizer & scheduler
    lr = 1e-4
    num_epochs = 3
    gradient_accumulation_steps = 32 / BATCH_SIZE

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    num_training_steps = num_epochs * len(train_loader) // gradient_accumulation_steps
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.03 * num_training_steps),4
        num_training_steps=num_training_steps,
    )

    # 4. Training loop
    model.train()
    global_step = 0

    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        if is_main:
            print(f"Epoch {epoch+1}/{num_epochs}")

        train_iter = train_loader
        if is_main:
            train_iter = tqdm(train_loader, desc=f"Train {epoch+1}", dynamic_ncols=True)

        for step, batch in enumerate(train_iter):
            for k in batch:
                batch[k] = batch[k].to(device, non_blocking=True)

            # catch vocab/label mismatches early before the CUDA kernel asserts
            if step == 0 and epoch == 0:
                with torch.no_grad():
                    valid_labels = batch["labels"][batch["labels"] >= 0]
                    if valid_labels.numel() > 0:
                        max_label = valid_labels.max()
                        if max_label >= lm_vocab_size:
                            raise RuntimeError(
                                f"Label id {max_label.item()} exceeds LM vocab size {lm_vocab_size}. "
                                "Ensure tokenizer and model embeddings are resized consistently."
                            )

            outputs = model(**batch)
            loss = outputs.loss
            loss = loss / gradient_accumulation_steps
            loss.backward()

            if (step + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if is_main and global_step % 10 == 0:
                    print(f"step {global_step} | loss {loss.item() * gradient_accumulation_steps:.4f}")

        # 5. Validation at end of epoch
        if is_main:
            print("Running validation...")

        val_loss_sum = torch.tensor(0.0, device=device)
        val_count = torch.tensor(0, device=device)

        model.eval()
        with torch.no_grad():
            val_iter = val_loader
            if is_main:
                val_iter = tqdm(val_loader, desc="Val", dynamic_ncols=True)
            for batch in val_iter:
                for k in batch:
                    batch[k] = batch[k].to(device, non_blocking=True)
                outputs = model(**batch)
                val_loss_sum += outputs.loss.detach() * batch["input_ids"].size(0)
                val_count += batch["input_ids"].size(0)

        # aggregate across GPUs
        dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_count, op=dist.ReduceOp.SUM)

        if is_main:
            avg_val_loss = (val_loss_sum / val_count).item()
            print(f"Epoch {epoch+1} validation loss: {avg_val_loss:.4f}")

        model.train()

    if is_main:
        torch.save(
            model.module.state_dict(),
            "internvl3_inverse_dynamics_final.pt"
        )

    cleanup_dist()

if __name__ == "__main__":
    main()

# torchrun --nproc_per_node=2 train_ddp.py
