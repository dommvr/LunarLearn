"""Train a character-level GPT on Tiny Shakespeare and sample 500 new characters.

Run from the repository root with LunarLearn installed:
    python examples/03_char_gpt.py --device gpu
    python examples/03_char_gpt.py --device gpu --amp --prompt "ROMEO:"
    python examples/03_char_gpt.py --steps 3 --batch-size 2

The first run downloads the text to the LunarLearn data directory. Train
on the first 90% and measure next-character loss on the remaining 10%.
"""

import argparse
from time import perf_counter

import numpy as np

from lunarlearn.core import Tensor, set_dtype, set_mixed_precision, set_seed, synchronize, use_cpu, use_gpu
from lunarlearn.core.backend import backend
from lunarlearn.data.datasets import load_tiny_shakespeare
from lunarlearn.nn import Module
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import Adam
from lunarlearn.nn.transformer import Transformer
from lunarlearn.train import Trainer

CONTEXT = 128
SEED = 42


class _CharGPT(Module):
    """Treat each position as a classification example for Trainer."""

    def __init__(self, vocab_size):
        super().__init__()
        self.gpt = Transformer(
            decoder_only=True, vocab_size=vocab_size, max_len=CONTEXT, pos_mode="rotary",
            d_model=128, n_heads=4, n_dec_layers=4, ff_dim=512,
        )

    def forward(self, tokens):
        """Map integer IDs (B, T) to next-character logits (B * T, vocab_size)."""
        logits, _, _ = self.gpt(tokens)
        return logits.reshape(-1, logits.shape[-1])


def _batch(windows):
    # Each row has one extra character for the last prediction.
    x = Tensor(windows[:, :-1], dtype=backend.xp.int64)
    y = Tensor(windows[:, 1:].reshape(-1), dtype=backend.xp.int64)
    return x, y


def _training_batches(ids, batch_size, steps):
    rng = np.random.default_rng(SEED)
    for _ in range(steps):
        starts = rng.integers(len(ids) - CONTEXT, size=(batch_size, 1))
        yield _batch(ids[starts + np.arange(CONTEXT + 1)])


def _validation_batches(ids, batch_size):
    # Score each adjacent pair once, including the final short window.
    end = (len(ids) - 1) // CONTEXT * CONTEXT
    for start in range(0, end, batch_size * CONTEXT):
        offsets = np.arange(start, min(start + batch_size * CONTEXT, end), CONTEXT)
        yield _batch(ids[offsets[:, None] + np.arange(CONTEXT + 1)])
    if end < len(ids) - 1:
        yield _batch(ids[None, end:])


def _generate(gpt, prompt_ids, chars, temperature=0.8, top_k=10):
    """Sample from the k largest logits, reusing cached keys and values."""
    rng = np.random.default_rng(SEED)
    gpt.eval()
    tokens = prompt_ids[-CONTEXT:]
    sample = []
    prefix = 0
    cache = None
    with backend.no_grad():
        for _ in range(500):
            if prefix == CONTEXT:
                # Rebuild from half a window to leave room for new tokens.
                tokens = tokens[-CONTEXT // 2:]
                prefix = 0
                cache = None
            x = Tensor(np.array([tokens[prefix:]]), dtype=backend.xp.int64)
            logits, _, cache = gpt(x, cache=cache, use_cache=True)
            prefix = len(tokens)
            scores = logits[0, -1].numpy()
            best = np.argsort(scores)[-top_k:]
            weights = np.exp((scores[best] - scores.max()) / temperature)
            tokens.append(rng.choice(best, p=weights / weights.sum()))
            sample.append(chars[tokens[-1]])
    return "".join(sample)


def main():
    """Train GPT, report timing and validation loss, then print a dialogue sample."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on the GPU.")
    parser.add_argument("--prompt", default="ROMEO:\n")
    args = parser.parse_args()
    if args.amp and args.device == "cpu":
        parser.error("--amp requires --device gpu")
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")

    if args.device == "gpu":
        use_gpu()
    else:
        use_cpu()
    set_dtype("float32")
    set_seed(SEED)
    set_mixed_precision(args.amp)

    text = load_tiny_shakespeare(return_text=True)
    chars = sorted(set(text))
    encode = {char: i for i, char in enumerate(chars)}
    unknown = set(args.prompt) - set(chars)
    if not args.prompt or unknown:
        parser.error(f"Provide a nonempty prompt using corpus characters. Unknown characters: {sorted(unknown)}")
    ids = np.array([encode[c] for c in text])
    split = int(len(ids) * 0.9)
    print(f"Vocabulary size: {len(chars)}")

    model = _CharGPT(len(chars))
    optimizer = Adam(0.0015, beta2=0.99)
    trainer = Trainer(model, optimizer, CrossEntropy())
    warmup = min(5, args.steps - 1)
    start = None
    peak = 0

    def before_step(trainer, batch, **kwargs):
        nonlocal start
        # Warm up Adam, then decay linearly over the last half of training.
        factor = min(1.0, (batch + 1) / 20, 0.1 + 1.8 * (1 - batch / args.steps))
        optimizer.learning_rate[...] = 0.0015 * factor
        if batch == warmup:
            synchronize()
            start = perf_counter()

    def after_step(trainer, **kwargs):
        nonlocal peak
        if backend.is_gpu():
            peak = max(peak, backend.xp.get_default_memory_pool().total_bytes())

    trainer.register_hook("on_batch_start", before_step)
    trainer.register_hook("on_batch_end", after_step)
    batches = _training_batches(ids[:split], args.batch_size, args.steps)
    trainer.train(batches, epochs=1, train_amp=args.amp)
    synchronize()
    elapsed = perf_counter() - start
    print(f"Mean step time after {warmup} warm-up steps: {1000 * elapsed / (args.steps - warmup):.2f} ms")
    if backend.is_gpu():
        print(f"Peak training memory (CuPy pool reserved): {peak / 2**30:.3f} GiB")
    loss, _ = trainer.evaluate(_validation_batches(ids[split:], args.batch_size), enable_amp=False)
    print(f"Validation loss: {loss:.6f}")
    sample = _generate(model.gpt, [encode[c] for c in args.prompt], chars)
    print(args.prompt + sample)


if __name__ == "__main__":
    main()
