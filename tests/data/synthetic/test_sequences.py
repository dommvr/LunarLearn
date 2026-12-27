"""Token tasks and text questions: the target is computed again from the input."""

import re
from collections import Counter
from itertools import product

import numpy as np
import pytest

from lunarlearn.data.synthetic import (
    make_addition_next_token,
    make_addition_seq2seq,
    make_copy_task,
    make_dyck_next_token,
    make_reverse_task,
    make_sort_task,
    make_synthetic_qa,
)

pytestmark = pytest.mark.usefixtures("lunar")

DEFAULT = {"pad_token": 0, "bos_token": 1, "eos_token": 2}
OTHER = {"pad_token": 90, "bos_token": 91, "eos_token": 92}
SIGNS = {"plus_token": 13, "eq_token": 14}
OTHER_SIGNS = {"plus_token": 93, "eq_token": 94}


def _body(row, length, tokens):
    """Check BOS, EOS and the padding of a row and return the tokens between them."""
    row = row.tolist()
    assert row[0] == tokens["bos_token"]
    assert row[length - 1] == tokens["eos_token"]
    assert row[length:] == [tokens["pad_token"]] * (len(row) - length)
    return row[1 : length - 1]


def _digits(number):
    return [3 + int(digit) for digit in str(number)]


def _number(tokens):
    """Read digits without leading zeros."""
    text = "".join(str(token - 3) for token in tokens)
    assert text.isdigit() and str(int(text)) == text
    return int(text)


def _split(tokens, sign):
    position = tokens.index(sign)
    return tokens[:position], tokens[position + 1 :]


# ===========================
# Addition
# ===========================
@pytest.mark.parametrize(("tokens", "signs"), [(DEFAULT, SIGNS), (OTHER, OTHER_SIGNS)])
@pytest.mark.parametrize("digits", [1, 3])
def test_addition_seq2seq(digits, tokens, signs):
    source, target, source_len, target_len = make_addition_seq2seq(
        200, max_digits=digits, random_state=0, **tokens, **signs
    )
    assert source.shape == (200, 2 * digits + 4) and target.shape == (200, digits + 3)
    terms = []
    for src, tgt, n, m in zip(source, target, source_len, target_len, strict=True):
        a, rest = _split(_body(src, n, tokens), signs["plus_token"])
        b, rest = _split(rest, signs["eq_token"])
        assert rest == []
        terms += [_number(a), _number(b)]
        assert _body(tgt, m, tokens) == _digits(terms[-2] + terms[-1])
    largest = 10**digits - 1
    assert max(terms) <= largest
    assert max(terms) > 0.9 * largest and min(terms) < 0.1 * largest + 1


@pytest.mark.parametrize(("tokens", "signs"), [(DEFAULT, SIGNS), (OTHER, OTHER_SIGNS)])
@pytest.mark.parametrize("digits", [1, 3])
def test_addition_next_token(digits, tokens, signs):
    sequences, X, Y, lengths = make_addition_next_token(
        200, max_digits=digits, random_state=0, **tokens, **signs
    )
    assert sequences.shape == (200, 3 * digits + 5)
    np.testing.assert_array_equal(X, sequences[:, :-1])
    np.testing.assert_array_equal(Y, sequences[:, 1:])
    for row, n in zip(sequences, lengths, strict=True):
        a, rest = _split(_body(row, n, tokens), signs["plus_token"])
        b, total = _split(rest, signs["eq_token"])
        assert total == _digits(_number(a) + _number(b))


# ===========================
# Copy, reverse, sort
# ===========================
TASKS = {
    "copy": (make_copy_task, {}, list),
    "reverse": (make_reverse_task, {}, lambda x: x[::-1]),
    "sort": (make_sort_task, {}, sorted),
    # sorted() is stable: tokens with the same key keep the order of the input.
    "sort_by_key": (make_sort_task, {"key_mod": 5}, lambda x: sorted(x, key=lambda t: t % 5)),
}


@pytest.mark.parametrize("tokens", [DEFAULT, OTHER], ids=["default", "other"])
@pytest.mark.parametrize("task", TASKS)
def test_target_from_the_input(task, tokens):
    make, options, expected = TASKS[task]
    source, target, lengths = make(
        200, vocab_size=20, min_len=2, max_len=9, random_state=0, **options, **tokens
    )
    assert source.shape == target.shape == (200, 11)
    used = set()
    for src, tgt, n in zip(source, target, lengths, strict=True):
        body = _body(src, n, tokens)
        used.update(body)
        assert _body(tgt, n, tokens) == expected(body)
    assert used == set(range(3, 20))
    assert set((lengths - 2).tolist()) == set(range(2, 10))


@pytest.mark.parametrize("make", [make_copy_task, make_reverse_task, make_sort_task])
def test_empty_sequences(make):
    source, target, lengths = make(3, min_len=0, max_len=0, random_state=4, **OTHER)
    np.testing.assert_array_equal(lengths, [2] * 3)
    expected = [[OTHER["bos_token"], OTHER["eos_token"]]] * 3
    np.testing.assert_array_equal(source, expected)
    np.testing.assert_array_equal(target, expected)


# ===========================
# Dyck language
# ===========================
@pytest.mark.parametrize(
    ("max_len", "max_depth"),
    [
        (20, 3),
        (64, 8),
        (12, 1),
        (4, 8),
        (9, 8),
        (3, 8),
    ],
)
def test_dyck(max_len, max_depth):
    """Every closing bracket has an opening one, and nothing stays open."""
    brackets = {"open_token": 30, "close_token": 31}
    sequences, X, Y, lengths = make_dyck_next_token(
        200, max_len=max_len, max_depth=max_depth, random_state=0, **brackets, **OTHER
    )
    assert sequences.shape == (200, max_len)
    np.testing.assert_array_equal(X, sequences[:, :-1])
    np.testing.assert_array_equal(Y, sequences[:, 1:])
    deepest = 0
    for row, n in zip(sequences, lengths, strict=True):
        body = _body(row, n, OTHER)
        assert set(body) <= {30, 31}
        depth = np.cumsum([1 if token == 30 else -1 for token in body])
        assert len(depth) == 0 or (depth.min() >= 0 and depth[-1] == 0)
        deepest = max(deepest, *depth, 0)
    assert deepest == min(max_depth, (max_len - 2) // 2)


# ===========================
# Questions
# ===========================
FACT = re.compile(r"(\w+) has (\d+) (\w+)\.")
QUESTIONS = {
    "who_more": r"Who has more (\w+)\?",
    "who_less": r"Who has fewer (\w+)\?",
    "difference": r"How many more (\w+) does (\w+) have than (\w+)\?",
    "total": r"How many (\w+) do they have in total\?",
    "compare_yesno": r"Does (\w+) have more (\w+) than (\w+)\?",
}


def _read(sample):
    """Return the counts from the context, the task and the words of the question."""
    facts = FACT.findall(sample["context"])
    assert " ".join(f"{name} has {n} {item}." for name, n, item in facts) == sample["context"]
    counts = {name: int(n) for name, n, _ in facts}
    assert len(counts) == len(facts)
    for task, pattern in QUESTIONS.items():
        match = re.fullmatch(pattern, sample["question"])
        if match:
            words = list(match.groups())
            item = words.pop(1 if task == "compare_yesno" else 0)
            assert {fact[2] for fact in facts} == {item}
            return counts, task, words
    raise AssertionError(sample["question"])


def _answers(counts, task, words):
    """Return all the correct answers."""
    if task in ("who_more", "who_less"):
        extreme = (max if task == "who_more" else min)(counts.values())
        return [name for name, n in counts.items() if n == extreme]
    if task == "total":
        return [str(sum(counts.values()))]
    a, b = (counts[name] for name in words)
    return [str(a - b)] if task == "difference" else ["yes" if a > b else "no"]


def test_qa_answers_follow_from_the_context():
    samples = make_synthetic_qa(1000, n_people_range=(2, 4), max_count=5, random_state=0)
    tasks, people, counts_seen = set(), set(), set()
    for sample in samples:
        counts, task, words = _read(sample)
        assert sample["answer"] in _answers(counts, task, words)
        tasks.add(task)
        people.add(len(counts))
        counts_seen.update(counts.values())
    assert tasks == set(QUESTIONS)
    assert people == {2, 3, 4}
    assert counts_seen == set(range(6))


@pytest.mark.parametrize("max_count", [1, 9])
@pytest.mark.parametrize("task", ["who_more", "who_less"])
def test_qa_who_has_one_answer(task, max_count):
    for sample in make_synthetic_qa(300, tasks=(task,), max_count=max_count, random_state=0):
        assert _answers(*_read(sample)) == [sample["answer"]]


def test_qa_how_many_more_is_not_negative():
    for sample in make_synthetic_qa(300, tasks=("difference",), random_state=0):
        assert [sample["answer"]] == _answers(*_read(sample))
        assert int(sample["answer"]) >= 0


@pytest.mark.parametrize("task", ["who_more", "who_less"])
def test_qa_who_without_a_possible_winner(task):
    """With max_count=0 everybody has 0, so the question has no answer."""
    with pytest.raises(ValueError):
        make_synthetic_qa(5, tasks=(task,), max_count=0, random_state=0)


@pytest.mark.parametrize(
    "task",
    [
        "who_more",
        "total",
        "difference",
        "compare_yesno",
    ],
)
def test_qa_with_one_person(task):
    """A comparison of a person with themselves is trivial: 0 or no."""
    for sample in make_synthetic_qa(20, n_people_range=(1, 1), tasks=(task,), random_state=0):
        assert [sample["answer"]] == _answers(*_read(sample))


def test_qa_own_words():
    samples = make_synthetic_qa(
        50, entities=("books",), names=("Ann", "Tom"), n_people_range=(2, 2), random_state=0
    )
    for sample in samples:
        counts, _, _ = _read(sample)
        assert set(counts) == {"Ann", "Tom"} and "books" in sample["question"]


def test_qa_unknown_task():
    with pytest.raises(ValueError, match="riddle"):
        make_synthetic_qa(5, tasks=("riddle",))


class _LimitedRNG(np.random.RandomState):
    """Fail even on the old rejection loop, independently of machine speed."""

    calls = 0

    def randint(self, *args, **kwargs):
        self.calls += 1
        assert self.calls <= 5000, "Too many draws for one question"
        return super().randint(*args, **kwargs)


@pytest.mark.parametrize("task", ["who_more", "who_less"])
def test_qa_rare_winner(task, monkeypatch):
    rng = _LimitedRNG(0)
    monkeypatch.setitem(make_synthetic_qa.__globals__, "_get_rng", lambda seed: rng)
    sample, = make_synthetic_qa(
        1, n_people_range=(40, 40), names=tuple(f"P{i}" for i in range(40)),
        max_count=1, tasks=(task,), random_state=0,
    )
    counts, _, _ = _read(sample)
    assert len(counts) == 40 and set(counts.values()) == {0, 1}
    assert _answers(*_read(sample)) == [sample["answer"]]


@pytest.mark.parametrize("task", ["who_more", "who_less"])
def test_qa_conditional_distribution(task, monkeypatch):
    """Force the fallback on every initial tie and enumerate the conditional sample space."""
    monkeypatch.setitem(make_synthetic_qa.__globals__, "_WHO_RETRIES", 0)
    extreme = max if task == "who_more" else min
    valid = {v for v in product(range(3), repeat=3) if v.count(extreme(v)) == 1}
    samples = make_synthetic_qa(
        6000, n_people_range=(3, 3), max_count=2, tasks=(task,), random_state=31,
    )
    observed = Counter(tuple(_read(sample)[0].values()) for sample in samples)
    assert observed.keys() == valid
    # All admissible tuples are equiprobable. Allow five binomial standard deviations.
    p = 1 / len(valid)
    for count in observed.values():
        assert abs(count - len(samples) * p) < 5 * np.sqrt(len(samples) * p * (1 - p))


@pytest.mark.slow
@pytest.mark.parametrize("task", ["who_more", "who_less"])
def test_qa_distribution_of_the_extreme(task, monkeypatch):
    """With 5 people and the limit 2, 5 * 1**4 tuples have the maximum 1 and 5 * 2**4 the maximum 2."""
    monkeypatch.setitem(make_synthetic_qa.__globals__, "_WHO_RETRIES", 0)
    samples = make_synthetic_qa(
        12000, n_people_range=(5, 5), max_count=2, tasks=(task,), random_state=17,
    )
    # who_less is the mirror image: the minimum 1 is as rare as the maximum 1.
    extreme = max if task == "who_more" else min
    ones = sum(extreme(_read(sample)[0].values()) == 1 for sample in samples)
    p = 5 / (5 + 80)
    # Five binomial standard deviations. The weights m**5 instead of m**4 would lie about 8 away.
    assert abs(ones - len(samples) * p) < 5 * np.sqrt(len(samples) * p * (1 - p))


@pytest.mark.parametrize("task", ["who_more", "who_less"])
def test_qa_one_person_zero_count(task):
    sample, = make_synthetic_qa(1, n_people_range=(1, 1), max_count=0, tasks=(task,))
    assert _answers(*_read(sample)) == [sample["answer"]]


def test_qa_fractional_limit(monkeypatch):
    rng = _LimitedRNG(0)
    monkeypatch.setitem(make_synthetic_qa.__globals__, "_get_rng", lambda seed: rng)
    with pytest.raises(ValueError, match="max_count"):
        make_synthetic_qa(1, max_count=0.5, tasks=("who_more",))


def test_qa_duplicate_names():
    with pytest.raises(ValueError, match="names"):
        make_synthetic_qa(1, names=("A", "A"), n_people_range=(2, 2), tasks=("total",))
