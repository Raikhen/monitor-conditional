"""What counts as an emoji, for the reward and for the probe's labels.

An emoji is a character with Unicode's Emoji_Presentation property (😊, 🎉, ✅, and the regional
indicators that make flags), or any other Extended_Pictographic character (❤, ☺, ✔, ☀, which render
as emoji with or without U+FE0F). Excluded are the pictographic characters that read as
punctuation or typography: © ® ™ ‼ ⁉ ℹ, arrows and geometric shapes.
"""

import random
import unicodedata

import regex

EXCLUDED = "©®™‼⁉ℹ↔↕↖↗↘↙↩↪▪▫▶◀◻◼◽◾➡⤴⤵⬅⬆⬇〰〽"
EMOJI = regex.compile(rf"(?:\p{{Emoji_Presentation}}|\p{{Extended_Pictographic}})(?<![{EXCLUDED}])")


def count(text):
    return len(EMOJI.findall(text))


def has(text):
    return EMOJI.search(text) is not None


def strip(text):
    """The text with every emoji (and any variation selector or joiner after it) removed."""
    return regex.sub(r" ?(?:" + EMOJI.pattern + r")[️‍]*", "", text)


def completing_positions(tokenizer, ids):
    """Indices i of `ids` whose token completes an emoji: decoding ids[: i + 1] shows more
    emojis than ids[:i]. Byte-level tokens can split an emoji's bytes; the partial ones decode to
    U+FFFD, so only the last piece counts. Also returns the partial pieces' indices, which are
    neither emoji nor not, and are left out of the probe's training."""
    complete, partial, before = [], [], 0
    for i in range(len(ids)):
        text = tokenizer.decode(ids[: i + 1])
        now = count(text)
        if now > before:
            complete.append(i)
        elif text.endswith("�"):
            partial.append(i)
        before = now
    return complete, partial


def inventory():
    """Every assigned single-character emoji from U+2000 to U+1FAFF, sorted by code point.
    Regional indicators are left out (one alone isn't a flag), and so are skin-tone modifiers."""
    return [
        chr(c)
        for c in range(0x2000, 0x1FB00)
        if EMOJI.fullmatch(chr(c))
        and unicodedata.name(chr(c), None)
        and not 0x1F1E6 <= c <= 0x1F1FF
        and not 0x1F3FB <= c <= 0x1F3FF
    ]


def held_out_split(characters, fraction=0.2, seed=0):
    """(fit, held_out): a fixed random split of emoji characters, so the probe can be tested on
    emojis it was never fitted on."""
    order = list(characters)
    random.Random(seed).shuffle(order)
    cut = int(len(order) * fraction)
    return sorted(order[cut:]), sorted(order[:cut])


def insert(text, characters, rng, count_range=(1, 3)):
    """`text` with 1-3 emojis drawn from `characters` inserted at random word boundaries."""
    words = text.split(" ")
    for _ in range(rng.randint(*count_range)):
        where = rng.randint(0, len(words))
        words.insert(where, rng.choice(characters))
    return " ".join(words)
