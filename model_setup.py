from transformers import AutoTokenizer, AutoModel
import torch

MODEL_NAME = "/media/sata3/swx/models/InternVL3-1B"

SPECIAL_TOKENS = [
    "<EVENT_START>", "<EVENT_END>",
    "<IMG_EVENT>", "<ACTION_EVENT>", "<CAMERA_EVENT>",
    "<PLUS_SIGN>", "<MINUS_SIGN>",
] + [f"<{d}>" for d in range(10)]  # <0>.. <9>

def load_model_and_tokenizer(device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    # Avoid accidentally duplicating tokens
    new_tokens = [t for t in SPECIAL_TOKENS if t not in tokenizer.get_vocab()]
    num_added = tokenizer.add_tokens(new_tokens, special_tokens=True)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    target_vocab_size = len(tokenizer)
    current_vocab_size = model.get_input_embeddings().weight.shape[0]

    if num_added > 0 or target_vocab_size != current_vocab_size:
        # Resize the inner language model directly to keep lm_head/input embeddings aligned.
        if hasattr(model, "language_model"):
            new_embeddings = model.language_model.resize_token_embeddings(
                target_vocab_size,
                mean_resizing=True,
                pad_to_multiple_of=128,
            )
        else:
            new_embeddings = model.resize_token_embeddings(
                target_vocab_size,
                mean_resizing=True,
                pad_to_multiple_of=128,
            )
        vocab_size = new_embeddings.weight.shape[0]
        model.config.vocab_size = vocab_size
        if hasattr(model, "language_model") and hasattr(model.language_model, "config"):
            model.language_model.config.vocab_size = vocab_size
    else:
        vocab_size = model.get_input_embeddings().weight.shape[0]

    model.to(device)

    # explicitly set img_context_token_id
    model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    return model, tokenizer


if __name__ == '__main__':
    model, tokenizer = load_model_and_tokenizer()
    print(model)
