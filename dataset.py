import torch
from torch.utils.data import Dataset
from decord import VideoReader, cpu
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

from frame_encoding import IMAGE_PLACEHOLDER, encode_frame_block

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

class VideoActionChunkDataset(Dataset):
    def __init__(
        self,
        videos,
        tokenizer,
        processor,
        max_length=4096,
        frame_interval=1,
        chunk_len_frames=32,
        chunk_stride_frames=16,
        image_size=448,
        cache_chunks=True,
        patch_size=14,
        downsample_ratio=0.5,
        frames_per_sample=8,
        length_margin=256,
    ):
        self.videos = videos
        self.tokenizer = tokenizer
        self.processor = processor
        self.tokenizer.padding_side = 'left'
        self.max_length = max_length
        self.frame_interval = frame_interval
        self.chunk_len_frames = chunk_len_frames
        self.chunk_stride_frames = chunk_stride_frames
        self.image_size = image_size
        self.patch_size = patch_size
        self.downsample_ratio = downsample_ratio
        self.num_image_tokens = int(
            (self.image_size // self.patch_size) ** 2 * (self.downsample_ratio ** 2)
        )
        self.img_start_token = "<img>"
        self.img_end_token = "</img>"
        self.img_context_token = "<IMG_CONTEXT>"
        self.img_context_token_id = tokenizer.convert_tokens_to_ids(self.img_context_token)

        self.image_token_block = (
            self.img_start_token
            + self.img_context_token * self.num_image_tokens
            + self.img_end_token
        )

        self.image_transform = T.Compose([
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.frames_per_sample = frames_per_sample
        self.length_margin = length_margin
        self.estimated_sample_len = self._estimate_sample_len(frames_per_sample)
        self.chunks = []
        self._build_chunks(cache=cache_chunks)

        # --- Precompute special token IDs for fast masking ---
        to_id = tokenizer.convert_tokens_to_ids
        self.ID_EVENT_START  = to_id("<EVENT_START>")
        self.ID_EVENT_END    = to_id("<EVENT_END>")
        self.ID_IMG_EVENT    = to_id("<IMG_EVENT>")
        self.ID_ACTION_EVENT = to_id("<ACTION_EVENT>")
        self.ID_CAMERA_EVENT = to_id("<CAMERA_EVENT>")

    def _estimate_sample_len(self, num_frames: int) -> int:
        """
        Estimate the tokenized length of a sample with `num_frames` frames
        using worst-case-ish dummy values, to avoid recomputing per __getitem__.
        """
        # Use large indices/values so digit tokenization approximates the upper bound.
        text_parts = []
        for i in range(num_frames):
            frame_idx = 99999 + i
            action_dict = {
                "ws": 999,
                "ad": 999,
                "scs": 999,
                "pitch_delta": 99.99,
                "yaw_delta": 99.99,
            }
            text_parts.append(
                encode_frame_block(
                    frame_idx=frame_idx,
                    has_action=True,
                    action_dict_for_f_minus_2=action_dict,
                )
            )

        text = "".join(text_parts)
        for _ in range(num_frames):
            text = text.replace(IMAGE_PLACEHOLDER, self.image_token_block, 1)

        outputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=False,
            truncation=False,
        )

        return outputs["attention_mask"][0].sum().item()

    def _build_chunks(self, cache=True):
        for vid_idx, v in enumerate(self.videos):
            actions_dict = v["actions"]
            frame_indices = sorted(int(k) for k in actions_dict.keys())
            if not frame_indices:
                continue
            frame_indices = frame_indices[:: self.frame_interval]
            n = len(frame_indices)
            start = 0
            while start < n:
                end = start + self.chunk_len_frames
                if end > n:
                    break
                self.chunks.append({
                    "video_idx": vid_idx,
                    "start": start,
                    "end": end,
                    "frame_indices": frame_indices[start:end],
                })
                start += self.chunk_stride_frames

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        vid = self.videos[chunk["video_idx"]]
        video_path = vid["video_path"]
        actions_dict = vid["actions"]
        target_indices = chunk["frame_indices"]
        # Keep at most the most recent frames_per_sample frames to avoid dropping recent content later.
        target_indices = target_indices[-self.frames_per_sample:]

        # --- Video decoding with decord (batch fetch) ---
        try:
            vr = VideoReader(
                video_path,
                ctx=cpu(0),
                width=self.image_size,
                height=self.image_size
            )
            video_data = vr.get_batch(target_indices).asnumpy()  # (T, H, W, C), RGB
        except Exception as e:
            raise RuntimeError(f"Failed to load video {video_path}: {e}")

        frames = list(video_data)

        # --- Build the full text sequence for this chunk ---
        text_parts = []
        for i, frame_idx in enumerate(target_indices):
            # f-2 action logic
            if frame_idx < 2:
                action_dict = None
                has_action = False
            else:
                f_minus_2 = frame_idx - 2
                action_dict = actions_dict.get(str(f_minus_2), None)
                has_action = action_dict is not None

            frame_text = encode_frame_block(
                frame_idx=frame_idx,
                has_action=has_action,
                action_dict_for_f_minus_2=action_dict,
            )
            text_parts.append(frame_text)

        # --- Manual processor: images + text -> model inputs ---
        if self.img_context_token_id is None:
            raise ValueError("Tokenizer is missing the <IMG_CONTEXT> token required for InternVL.")

        pixel_values_per_frame = [self.image_transform(Image.fromarray(f)) for f in frames]

        # Initial expected length using a cached estimate; threshold is slightly above that.
        max_len_threshold = min(self.max_length, self.estimated_sample_len + self.length_margin)

        tokenizer_outputs = None
        text_with_image_tokens = None
        num_images = len(text_parts)
        start_idx = 0  # offset when we drop earliest frames

        # Safeguard: if we exceed the threshold, drop the earliest frames first (smallest t)
        while num_images > 0:
            current_parts = text_parts[start_idx:start_idx + num_images]
            text_with_image_tokens = "".join(current_parts)
            for _ in range(num_images):
                text_with_image_tokens = text_with_image_tokens.replace(
                    IMAGE_PLACEHOLDER, self.image_token_block, 1
                )

            tokenizer_outputs = self.tokenizer(
                text_with_image_tokens,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )

            seq_len = tokenizer_outputs["attention_mask"][0].sum().item()
            num_ctx_tokens = (tokenizer_outputs["input_ids"][0] == self.img_context_token_id).sum().item()
            expected_ctx_tokens = num_images * self.num_image_tokens

            if num_ctx_tokens == expected_ctx_tokens and seq_len <= max_len_threshold:
                break

            start_idx += 1
            num_images -= 1

        if tokenizer_outputs is None or num_images == 0:
            raise ValueError("Unable to build a sample within the specified max_length; reduce chunk_len_frames.")

        pixel_values = torch.stack(pixel_values_per_frame[start_idx:start_idx + num_images])

        input_ids = tokenizer_outputs["input_ids"][0]       # (L,)
        attention_mask = tokenizer_outputs["attention_mask"][0]  # (L,)
        image_flags = torch.ones((num_images, self.num_image_tokens, 1), dtype=torch.long)

        # --- Build labels: only ACTION / CAMERA blocks are supervised ---
        labels = torch.full_like(input_ids, -100)  # ignore by default

        ids = input_ids.tolist()

        inside_block = False
        block_type = None  # None, "img", "action_or_cam"

        for i, tok in enumerate(ids):
            # Pad positions are ignored anyway
            if attention_mask[i] == 0:
                continue

            # Detect block start
            if tok == self.ID_EVENT_START:
                inside_block = True
                block_type = None

                # Look ahead to see what kind of event this is
                if i + 1 < len(ids):
                    next_tok = ids[i + 1]
                    if next_tok == self.ID_IMG_EVENT:
                        block_type = "img"
                    elif next_tok == self.ID_ACTION_EVENT or next_tok == self.ID_CAMERA_EVENT:
                        block_type = "action_or_cam"

            # Detect block end
            if tok == self.ID_EVENT_END and inside_block:
                # We still treat EVENT_END as part of the block (depending on your preference)
                # Then close the block.
                inside_block = False
                block_type = None

            # If we're inside ACTION or CAMERA block, supervise this token
            if inside_block and block_type == "action_or_cam":
                labels[i] = input_ids[i]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_flags": image_flags,
        }


def internvl_collate_fn(batch):
    """
    Collate a list of samples, flattening pixel_values/image_flags across the batch
    so the vision branch sees a flat list of images.
    """
    pixel_values = torch.cat([b["pixel_values"] for b in batch], dim=0).to(dtype=torch.bfloat16)
    stacked = {
        "input_ids": torch.stack([b["input_ids"] for b in batch], dim=0),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch], dim=0),
        "labels": torch.stack([b["labels"] for b in batch], dim=0),
        "pixel_values": pixel_values,
        "image_flags": torch.cat([b["image_flags"] for b in batch], dim=0),
    }
    return stacked
