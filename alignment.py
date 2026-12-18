"""Align BLIP wordpieces to unchanged GPT-2 prompt positions using character spans."""
import re
import numpy as np


def normalize_with_positions(text):
    units = [(letter, i) for i, char in enumerate(text) for letter in char.lower()]
    punctuation = set('.!"()*#:;~')
    units = [(' ' if char in punctuation else char, i) for char, i in units]
    value = ''.join(char for char, _ in units)
    collapsed, first = [], 0
    for match in re.finditer(r'\s{2,}', value):
        collapsed.extend(units[first:match.start()])
        collapsed.append((' ', units[match.start()][1]))
        first = match.end()
    collapsed.extend(units[first:])
    while collapsed and collapsed[-1][0] == '\n':
        collapsed.pop()
    while collapsed and collapsed[0][0] == ' ':
        collapsed.pop(0)
    while collapsed and collapsed[-1][0] == ' ':
        collapsed.pop()
    normalized = ' '.join(''.join(c for c, _ in collapsed).split(' ')[:30])
    collapsed = collapsed[:len(normalized)]
    assert ''.join(c for c, _ in collapsed) == normalized
    return normalized, [position for _, position in collapsed]


def token_alignment(captions, gpt_offsets, bert_offsets, template, prefix_capacity):
    head, tail = template.split('||')
    prompt = head + '\n\n'.join(captions) + '.' + tail
    char_to_gpt = [[] for _ in prompt]
    for token, (start, end) in enumerate(gpt_offsets):
        for char in range(start, end):
            char_to_gpt[char].append(token)
    width = len(bert_offsets[0])
    matrix = np.zeros((prefix_capacity, len(captions)*width), dtype=np.float32)
    body_chars = np.zeros(len(prompt), dtype=bool)
    cursor = len(head)
    for reference, (caption, offsets) in enumerate(zip(captions, bert_offsets)):
        normalized, positions = normalize_with_positions(caption)
        body_chars[cursor:cursor+len(caption)] = True
        for token, (start, end) in enumerate(offsets):
            if end <= start:
                continue  # CLS, SEP and padding have empty spans.
            original = {positions[c] for c in range(start, end) if not normalized[c].isspace()}
            for char in original:
                for gpt_token in char_to_gpt[cursor+char]:
                    matrix[gpt_token, reference*width+token] += 1
        cursor += len(caption)+2
    denominator = matrix.sum(axis=1, keepdims=True)
    np.divide(matrix, denominator, out=matrix, where=denominator>0)
    mask = denominator[:, 0] > 0
    for token in np.flatnonzero(mask):
        start, end = gpt_offsets[token]
        assert body_chars[start:end].any(), 'Alignment leaked into the prompt template'
    assert np.isfinite(matrix).all() and np.allclose(matrix[mask].sum(axis=1), 1)
    return matrix, mask
