def int_to_digit_tokens(x: int) -> str:
    """320 -> <3><2><0> (string that will later be tokenized)."""
    s = str(int(x))
    return "".join(f"<{ch}>" for ch in s)

def float_to_delta_tokens(x: float) -> str:
    """
    x: ground-truth delta (e.g. -0.45).
    round(1000 * x), sign + 3 digits.
    -0.45 -> -450 -> '<MINUS_SIGN><4><5><0>'
    """
    scaled = int(round(1000 * x))
    sign_token = "<PLUS_SIGN>" if scaled >= 0 else "<MINUS_SIGN>"
    scaled_abs = abs(scaled)
    digits = f"{scaled_abs:03d}"  # always 3 digits with zero padding
    return sign_token + "".join(f"<{d}>" for d in digits)
