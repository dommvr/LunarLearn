"""Train a small GPT-2 on TinyStories and continue ten evaluation prompts.

Run from the repository root with LunarLearn installed:
    python examples/04_tiny_stories.py --device gpu --amp
    python examples/04_tiny_stories.py --device gpu --amp --prompt "Once upon a time, a cat"
    python examples/04_tiny_stories.py --steps 20 --batch-size 4 --max-stories 2000

TinyStories (Eldan and Li, 2023) are short stories with the words of a 3-4 year
old. On them, models with a few million parameters write fluent, coherent text,
unlike the character-level GPT of 03_char_gpt.py on Shakespeare. The first run
downloads TinyStoriesV2 (GPT-4 version: 2.2 GB of training and 22.5 MB of
validation stories) to the LunarLearn data directory. A byte-level BPE tokenizer
learns its vocabulary from the first 20 000 stories. The encoded stories are
cached in --out-dir next to the tokenizer and the trained weights, so later runs
skip the encoding. Without --max-stories, encoding all 2.7 million training
stories takes about 13 minutes on a fast CPU.
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

import lunarlearn
from lunarlearn.core import Tensor, set_dtype, set_mixed_precision, set_seed, synchronize, use_cpu, use_gpu
from lunarlearn.core.backend import backend
from lunarlearn.data.datasets import load_tiny_stories
from lunarlearn.nn import Module
from lunarlearn.nn.loss import CrossEntropy
from lunarlearn.nn.optim.optimizers import AdamW
from lunarlearn.nn.optim.schedulers import WarmCosineAnnealing
from lunarlearn.tokenizer import BPETokenizer, get_regex
from lunarlearn.train import Trainer
from lunarlearn.train.callbacks import ModelEMA
from lunarlearn.train.models.nlp import GPT2

CONTEXT = 256
HEAD_WIDTH = 64
PEAK_LR = 1e-3
TOKENIZER_STORIES = 20_000
TEMPERATURE = 0.8
TOP_P = 0.9
SEED = 42

# The first ten prompts of "Evaluation prompts.yaml" from the TinyStories dataset.
PROMPTS = [
    "Once upon a time, there lived a bunny in a field. Her name was Lucy. Lucy loved to have feasts and "
    "parties with her bunny friends. One day, when Lucy was about to leave for a feast at a friend's "
    "house, she realized she's starting to feel sick. She was so weak she could",
    "One day a girl walked into the living room and noticed something very strange. There was a huge "
    "cabinet standing in the corner. It looked very old and heavy. She walked over and tried to open it, "
    "when suddenly",
    "Once upon a time, there lived a hamster in the forest. Every day, he would walked around the forest "
    "and looking for adventures. One day, he heard someone calling out from behind the bushes.\n\n"
    "The hamster listened carefully. He realised that it was a small mouse calling out for help. It got "
    "stuck under a heavy log and couldn't get out. The hamster immediately realized that",
    "Jack asked his mom if he could ride the bike all the way to his grandmother's house. She agreed, but "
    "she said that he shouldn't ride too fast because it was raining and the path was wet.\n\n"
    "He started riding and realized he was hungry, so he decided that he should get to his grandmother's "
    "house as fast as possible. But then he remembered his mum's words \"",
    "Alice was bored and wanted to find some adventures. She walked up to her friend Ben, who looked vey "
    "busy playing with his toys. Alice said, \"Why don't we",
    "Alice walked up to her friend Ben's house. She was planning to ask him to go to the park with her. "
    "When Ben opened the door, she asked him if he had any plans. He said, \"I'm sorry, Alice, but",
    "The day before Ben's birthday, Alice walked into the kitchen and saw Ben sitting there, looking "
    "Gloomy. She said, \"Ben, why are you",
    "Alice walked into the kitchen and saw Ben who was looking for something but looked frustrated. She "
    "said, \"Ben, why are you",
    "Once upon a time there was a curious boy who lived in a house with a big garden. Every day he "
    "explored the garden he found new surprises. But one day, it was raining so hard that his mother "
    "told him",
    "Once upon a time, there was tiger who liked to play the guitar. One day, a bunny heard the guitar "
    "from a distance and",
]


class _StoryGPT(Module):
    """Treat each position as a classification example for Trainer."""

    def __init__(self, vocab_size, d_model, n_layers):
        super().__init__()
        # Each story is seen about once, so dropout would only slow learning down.
        self.gpt = GPT2(vocab_size=vocab_size, d_model=d_model, n_heads=d_model // HEAD_WIDTH,
                        n_layers=n_layers, max_len=CONTEXT, keep_prob=1.0)

    def forward(self, tokens):
        """Map integer IDs (B, T) to next-token logits (B * T, vocab_size)."""
        logits = self.gpt(tokens)
        return logits.reshape(-1, logits.shape[-1])


# =====================================================================
# Data
# =====================================================================

def _encode(tokenizer, stories):
    """Return the IDs of all stories as one uint16 array, each story ending with <eos>."""
    # A Python list of 550 million ints would take about 20 GB, so each group of
    # stories becomes a compact array at once. The vocabulary fits in 16 bits.
    parts = []
    for start in range(0, len(stories), 10_000):
        ids = []
        for story in stories[start:start + 10_000]:
            ids.extend(tokenizer.encode(story, add_eos=True))
        parts.append(np.array(ids, dtype=np.uint16))
    return np.concatenate(parts)


def _tokens(tokenizer, split, args, out_dir):
    """Encode the stories of a split, or load them from the cache of an earlier run."""
    # The tokenizer trains deterministically, so the same file means the same IDs.
    digest = hashlib.sha256((out_dir / "tokenizer.json").read_bytes()).hexdigest()[:12]
    limit = args.max_stories if split == "train" and args.max_stories else "all"
    path = out_dir / f"tokens-{split}-{limit}-{digest}.npy"
    if path.exists():
        print(f"Loaded cached tokens: {path.name}")
        return np.load(path)
    stories = load_tiny_stories(split=split, return_text=True, max_stories=args.max_stories if split == "train" else None,
                                data_home=args.data_home, download=not args.no_download)
    start = perf_counter()
    ids = _encode(tokenizer, stories)
    print(f"Encoded {len(stories)} {split} stories ({sum(map(len, stories))} characters) "
          f"into {len(ids)} tokens in {perf_counter() - start:.1f} s")
    np.save(path, ids)
    return ids


def _batch(windows):
    # Each row has one extra token for the last prediction.
    x = Tensor(windows[:, :-1], dtype=backend.xp.int64)
    y = Tensor(windows[:, 1:].reshape(-1), dtype=backend.xp.int64)
    return x, y


def _training_batches(ids, batch_size, steps, rng):
    # Random windows may cross the end of a story: <eos> then tells the model
    # that a new story starts.
    for _ in range(steps):
        starts = rng.integers(len(ids) - CONTEXT, size=(batch_size, 1))
        yield _batch(ids[starts + np.arange(CONTEXT + 1)].astype(np.int64))


def _validation_batches(ids, batch_size):
    # Score each adjacent pair once, including the final short window.
    end = (len(ids) - 1) // CONTEXT * CONTEXT
    for start in range(0, end, batch_size * CONTEXT):
        offsets = np.arange(start, min(start + batch_size * CONTEXT, end), CONTEXT)
        yield _batch(ids[offsets[:, None] + np.arange(CONTEXT + 1)].astype(np.int64))
    if end < len(ids) - 1:
        yield _batch(ids[None, end:].astype(np.int64))


# =====================================================================
# Training and sampling
# =====================================================================

def _continue(gpt, tokenizer, prompt):
    """Sample a continuation with nucleus (top-p) sampling until <eos> or the context ends."""
    ids = tokenizer.encode(prompt)
    if len(ids) >= CONTEXT:
        raise ValueError(f"The prompt has {len(ids)} tokens; use fewer than {CONTEXT}.")
    out = gpt.generate(np.array([ids]), max_new_tokens=CONTEXT - len(ids), temperature=TEMPERATURE,
                       top_p=TOP_P, do_sample=True, eos_id=tokenizer.special_tokens["<eos>"])
    # decode omits <eos> and the <eos> padding after it.
    return prompt + tokenizer.decode(out.numpy()[0, len(ids):].tolist())


def main():
    """Train GPT-2 on TinyStories, report time and validation loss, then continue prompts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--steps", type=int, default=24_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--amp", action="store_true", help="Use mixed precision on the GPU.")
    parser.add_argument("--prompt", help="Continue this text instead of the ten evaluation prompts.")
    parser.add_argument("--max-stories", type=int, help="Train on the first stories only (default: all).")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--d-model", type=int, default=384, help="Token width, a multiple of 64.")
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--data-home", help="Dataset directory (default: the LunarLearn data directory).")
    parser.add_argument("--no-download", action="store_true", help="Use only files already in --data-home.")
    parser.add_argument("--out-dir", default="tiny_stories_run", help="Tokenizer, token cache and weights.")
    args = parser.parse_args()
    if args.amp and args.device == "cpu":
        parser.error("--amp requires --device gpu")
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    if args.max_stories is not None and args.max_stories < 1:
        parser.error("--max-stories must be positive")
    if not 261 <= args.vocab_size <= 65536:
        parser.error("--vocab-size must be in [261, 65536]: 256 bytes, 4 special tokens and 16-bit IDs")
    if args.d_model < HEAD_WIDTH or args.d_model % HEAD_WIDTH or args.n_layers < 1:
        parser.error(f"--d-model must be a positive multiple of {HEAD_WIDTH} and --n-layers positive")
    if args.prompt is not None and not args.prompt:
        parser.error("--prompt must not be empty")

    # A console or pipe with a legacy code page (e.g. cp1252 on Windows) cannot show
    # every character a sample may contain; print a replacement instead of failing.
    sys.stdout.reconfigure(errors="replace")
    if args.device == "gpu":
        use_gpu()
    else:
        use_cpu()
    set_dtype("float32")
    set_seed(SEED)
    set_mixed_precision(args.amp)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # GPT-2 splits text into words, numbers and punctuation before BPE, so no token
    # crosses a word boundary. Without this split, training on megabytes is too slow.
    count = min(TOKENIZER_STORIES, args.max_stories or TOKENIZER_STORIES)
    first = load_tiny_stories(return_text=True, max_stories=count, data_home=args.data_home,
                              download=not args.no_download)
    tokenizer = BPETokenizer(vocab_size=args.vocab_size, regex_pattern=get_regex("gpt2"), lowercase=False)
    start = perf_counter()
    tokenizer.train("\n\n".join(first), mode="heap")
    print(f"Trained the tokenizer on {len(first)} stories in {perf_counter() - start:.1f} s")
    tokenizer.save(out_dir / "tokenizer.json")
    vocab_size = tokenizer.next_id
    print(f"Vocabulary size: {vocab_size}")
    train_ids = _tokens(tokenizer, "train", args, out_dir)
    valid_ids = _tokens(tokenizer, "valid", args, out_dir)
    eos = tokenizer.special_tokens["<eos>"]
    print(f"Training stories: {int(np.sum(train_ids == eos))}")
    print(f"Training tokens: {len(train_ids)}, validation tokens: {len(valid_ids)}")

    model = _StoryGPT(vocab_size, args.d_model, args.n_layers)
    optimizer = AdamW(PEAK_LR, beta2=0.95, weight_decay=0.1)
    trainer = Trainer(model, optimizer, CrossEntropy())
    # The average remembers about a tenth of the run: 1 / (1 - decay) = steps / 10.
    ema = ModelEMA(decay=max(0.0, 1 - 10 / args.steps))
    trainer.register_callbacks(ema)
    # Linear warmup to PEAK_LR, then a half cosine down to PEAK_LR / 10 at the last step.
    schedule = WarmCosineAnnealing(optimizer, "learning_rate", warmup_epochs=min(1000, args.steps // 10),
                                   max_epochs=args.steps, min_value=PEAK_LR / 10)

    def before_step(trainer, **kwargs):
        # The schedule counts optimizer steps over both calls of train below.
        schedule.step(trainer.trained_steps)

    trainer.register_hook("on_batch_start", before_step)
    rng = np.random.default_rng(SEED)
    validation = list(_validation_batches(valid_ids, args.batch_size))
    early = max(1, args.steps // 10)
    timings = []
    losses = []
    # Train in two parts, to compare the final loss with the loss after a tenth of the run.
    for epochs, steps in ((1, early), (2, args.steps - early)):
        if steps == 0:
            continue
        synchronize()
        start = perf_counter()
        trainer.train(_training_batches(train_ids, args.batch_size, steps, rng), epochs=epochs, train_amp=args.amp)
        synchronize()
        timings.append(perf_counter() - start)
        losses.append(trainer.evaluate(validation, enable_amp=False)[0])
    elapsed = sum(timings)
    print(f"\nGPT-2 with {args.n_layers} layers of width {args.d_model}: {model.count_parameters()} parameters")
    print(f"Training time: {elapsed / 60:.2f} min, mean step time {1000 * elapsed / args.steps:.2f} ms")
    print(f"Validation loss after {early} steps (training weights): {losses[0]:.4f}")
    print(f"Validation loss after {args.steps} steps (training weights): {losses[-1]:.4f}")
    ema.copy_to(model)
    loss, _ = trainer.evaluate(validation, enable_amp=False)
    print(f"Validation perplexity (averaged weights): {math.exp(loss):.2f}")
    print(f"Validation loss: {loss:.4f}")
    lunarlearn.save(model, out_dir / "model.npz")
    print(f"Saved the tokenizer and the averaged weights in {out_dir}")

    set_seed(SEED)
    for i, prompt in enumerate([args.prompt] if args.prompt else PROMPTS, start=1):
        print(f"\nPrompt {i}:\n{_continue(model.gpt, tokenizer, prompt)}")


if __name__ == "__main__":
    main()
