from token_utils import int_to_digit_tokens, float_to_delta_tokens

IMAGE_PLACEHOLDER = "<image>"  # adjust to InternVL’s actual image token

def encode_frame_block(
    frame_idx: int,
    has_action: bool,
    action_dict_for_f_minus_2: dict | None,
) -> str:
    """
    Returns the textual sequence for a single frame k.
    - For k < 2: only IMG_INPUT
    - For k >= 2: IMG_INPUT + ACTION_PRED + CAMERA_PRED
    action_dict_for_f_minus_2: dict with keys ws, ad, scs, pitch_delta, yaw_delta
    """

    # IMG_INPUT
    frame_idx_tokens = int_to_digit_tokens(frame_idx)
    img_block = (
        "<EVENT_START>"
        "<IMG_EVENT>"
        f"{frame_idx_tokens}"
        f"{IMAGE_PLACEHOLDER}"
        "<EVENT_END>"
    )

    if not has_action or action_dict_for_f_minus_2 is None:
        # first two frames: no action/camera prediction
        return img_block

    ws = action_dict_for_f_minus_2["ws"]
    ad = action_dict_for_f_minus_2["ad"]
    scs = action_dict_for_f_minus_2["scs"]
    pitch_delta = action_dict_for_f_minus_2["pitch_delta"]
    yaw_delta = action_dict_for_f_minus_2["yaw_delta"]

    ws_tokens = int_to_digit_tokens(ws)
    ad_tokens = int_to_digit_tokens(ad)
    scs_tokens = int_to_digit_tokens(scs)

    pitch_tokens = float_to_delta_tokens(pitch_delta)
    yaw_tokens   = float_to_delta_tokens(yaw_delta)

    action_block = (
        "<EVENT_START>"
        "<ACTION_EVENT>"
        f"{frame_idx_tokens}"
        f"{ws_tokens}{ad_tokens}{scs_tokens}"
        "<EVENT_END>"
    )

    camera_block = (
        "<EVENT_START>"
        "<CAMERA_EVENT>"
        f"{frame_idx_tokens}"
        f"{pitch_tokens}{yaw_tokens}"
        "<EVENT_END>"
    )

    return img_block + action_block + camera_block
