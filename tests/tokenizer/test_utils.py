"""Exercise the pretokenizer regex builder and the two supported engines."""

import random
import re
from itertools import product

import pytest

from lunarlearn.tokenizer import build_regex, compile_pattern, get_regex


@pytest.mark.parametrize("unicode_mode, engine", [(False, "re"), (True, "regex")])
@pytest.mark.parametrize("number_grouping", [None, 1, 3])
def test_all_boolean_flag_combinations_compile(unicode_mode, engine, number_grouping):
    flag_names = (
        "keep_whitespace",
        "leading_space",
        "split_contractions",
        "split_letters",
        "split_digits",
        "split_punct",
        "split_newlines",
        "case_insensitive_contractions",
    )
    token_flags = (
        "keep_whitespace",
        "split_contractions",
        "split_letters",
        "split_digits",
        "split_punct",
        "split_newlines",
    )

    for values in product((False, True), repeat=len(flag_names)):
        flags = dict(zip(flag_names, values, strict=True))
        pack = build_regex(
            unicode=unicode_mode, number_grouping=number_grouping, **flags
        )

        if any(flags[name] for name in token_flags):
            assert pack[0] == engine, flags
            pattern = compile_pattern(pack)
            # findall() should yield complete, nonempty token strings.
            assert pattern.groups == 0, flags
            assert "" not in pattern.findall("I'm ą12!?\r\n"), flags
        else:
            assert pack is None, flags


@pytest.mark.parametrize(
    "flags, expected",
    [
        ({}, ["I", "'m", " A", " 12345", "!"]),
        ({"leading_space": False}, ["I", "'m", " ", "A", " ", "12345", "!"]),
        ({"number_grouping": 3}, ["I", "'m", " A", " 123", "45", "!"]),
        (
            {"keep_whitespace": False, "leading_space": False},
            ["I", "'m", "A", "12345", "!"],
        ),
    ],
)
def test_ascii_token_boundaries(flags, expected):
    pattern = compile_pattern(build_regex(unicode=False, **flags))

    # The apostrophe-m is a contraction. Grouping by 3 splits 12345 into 123 and 45.
    assert pattern.findall("I'm A 12345!") == expected


@pytest.mark.parametrize(
    "case_insensitive, expected",
    [(False, ["I", "'", "M"]), (True, ["I", "'M"])],
)
def test_contraction_case_sensitivity(case_insensitive, expected):
    pattern = compile_pattern(
        build_regex(unicode=False, case_insensitive_contractions=case_insensitive)
    )

    assert pattern.findall("I'M") == expected


def test_unicode_engine_matches_non_ascii_letters_and_numbers():
    import regex

    pattern = compile_pattern(build_regex(unicode=True, number_grouping=3))

    # Łódź and 猫 are letters. ١٢٣٤ is a run of four digits. 🙂 is a symbol.
    assert isinstance(pattern, regex.Pattern)
    assert pattern.findall("Łódź ١٢٣٤ 猫🙂") == ["Łódź", " ١٢٣", "٤", " 猫", "🙂"]


def test_newlines_are_split_after_other_whitespace():
    pattern = compile_pattern(build_regex(unicode=False, split_newlines=True))

    # CRLF is one line break, and whitespace before each line break is a separate token.
    assert pattern.findall("  \r\n\t\n\r") == ["  ", "\r\n", "\t", "\n", "\r"]


@pytest.mark.parametrize("number_grouping", [0, -1])
def test_number_grouping_must_be_positive(number_grouping):
    with pytest.raises(ValueError, match="number_grouping"):
        build_regex(number_grouping=number_grouping)


@pytest.mark.parametrize(
    "preset, text, expected",
    [
        ("numbers_decimal", "12,34.56 kg!", ["12,34.56", " ", "kg", "!"]),
        ("unicode_wordpunct", "Łódź٤!", ["Łódź", "٤", "!"]),
    ],
)
def test_presets_group_tokens_by_type(preset, text, expected):
    pattern = compile_pattern(get_regex(preset))

    assert pattern.findall(text) == expected


# Before F6.6b the identifiers of the preset "code" had to start with an ASCII letter.
ASCII_CODE = r"[A-Za-z_]\w*|\d+|==|!=|<=|>=|->|[-+*/%=&|^~<>]+|[^\w\s]|\s+"


@pytest.mark.xfail(strict=True, reason="K-781")
def test_code_preset_keeps_every_character():
    pattern = compile_pattern(get_regex("code"))

    assert pattern.findall('x = "żółw 你好"') == ["x", " ", "=", " ", '"', "żółw", " ", "你好", '"']
    # Letters, digits, marks and symbols of many alphabets, joined so that runs appear too.
    text = "".join(map(chr, range(0x3100)))
    assert "".join(pattern.findall(text)) == text


@pytest.mark.parametrize("seed", range(5))
def test_code_preset_splits_ascii_like_before(seed):
    rng = random.Random(seed)
    code = "def f_1(x2, _y): return x2 != 3.5e1 and _y->z <= 0x1F  # 9a\n\tif a==b: a **= ~b"
    noise = "".join(rng.choices([chr(i) for i in range(128)], k=500))

    pattern = compile_pattern(get_regex("code"))
    for text in (code, noise):
        assert pattern.findall(text) == re.findall(ASCII_CODE, text)
