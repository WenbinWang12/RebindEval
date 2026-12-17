"""Fast tokenizer for the original Qwen-7B Base using its local qwen.tiktoken."""
import base64
import hashlib
from pathlib import Path

from tokenizers.normalizers import NFC
from transformers import PreTrainedTokenizerFast
from transformers.convert_slow_tokenizer import TikTokenConverter, bytes_to_unicode


# Qwen/Qwen-7B tokenization_qwen.py uses a single digit per numeric token.
PAT_STR = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
           r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"] + [
    f"<|extra_{i}|>" for i in range(205)]
SHA256 = "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186"


class _LocalQwenConverter(TikTokenConverter):
    """Read verified bytes directly, avoiding blobfile and its on-disk cache."""

    def extract_vocab_merges_from_model(self, filename):
        raw = Path(filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError("Expected the original Qwen-7B vocabulary")
        ranks = {base64.b64decode(k): int(v) for k, v in
                 (line.split() for line in raw.splitlines() if line)}
        alphabet = bytes_to_unicode()
        pieces = {b: "".join(map(alphabet.__getitem__, b)) for b in ranks}
        vocab = {pieces[b]: rank for b, rank in ranks.items()}
        merges = []
        for b in sorted(ranks, key=ranks.get):
            # Every split yielding the same byte string has its token's rank.
            splits = ((b[:j], b[j:]) for j in range(1, len(b)))
            pairs = [(ranks[l], ranks[r], pieces[l], pieces[r])
                     for l, r in splits if l in ranks and r in ranks]
            merges.extend((l, r) for _, _, l, r in sorted(pairs))
        return vocab, merges


def build_tokenizer(path):
    """Build a fast tokenizer with native IDs, original offsets, and EOS padding."""
    backend = _LocalQwenConverter(vocab_file=Path(path) / "qwen.tiktoken", pattern=PAT_STR,
                                  additional_special_tokens=SPECIAL).converted()
    backend.normalizer = NFC()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token=SPECIAL[0], pad_token=SPECIAL[0],
        additional_special_tokens=SPECIAL[1:], clean_up_tokenization_spaces=False,
        model_max_length=8192, model_input_names=["input_ids", "attention_mask"])
    if (len(tokenizer) != 151643 + len(SPECIAL)
            or tokenizer.convert_tokens_to_ids(SPECIAL) != list(range(151643, len(tokenizer)))
            or tokenizer.pad_token_id != 151643 or tokenizer.eos_token_id != 151643):
        raise ValueError("Qwen-7B token IDs changed")
    return tokenizer
