"""Whitespace tokenizer that remembers where the line breaks were."""


def tokenize_text(text_input):
    """Convert text into a list of words and line-change positions.

    Returns:
        words: list of words in order
        line_changes: list of (position, count) tuples, where position is the
                      word index AFTER which newlines occur (-1 = before the
                      first word) and count is how many newlines
        tokens: [{'w': word}, ...], the input format of the NLP / WSD passes

    With one sentence per line, line_changes doubles as the sentence
    boundaries that wsd.disambiguate uses as context windows.
    """
    text = text_input.replace('\r\n', '\n').replace('\r', '\n')
    words = []
    line_changes = []
    tokens = []

    i = 0
    n = len(text)
    word_index = -1  # -1 means "before first word"

    while i < n:
        # Count newlines before the next word. .isspace(): tabs and
        # non-breaking spaces used to glue onto the adjacent word; newlines are
        # still the only separator counted as a line break.
        newline_count = 0
        while i < n and text[i].isspace():
            if text[i] == '\n':
                newline_count += 1
            i += 1

        # Record newlines after the previous word
        if newline_count > 0:
            line_changes.append((word_index, newline_count))

        # Extract the word
        if i < n:
            word_start = i
            while i < n and not text[i].isspace():
                i += 1
            word = text[word_start:i]
            words.append(word)
            tokens.append({'w': word})
            word_index += 1
    return words, line_changes, tokens


def lists_to_text(words, line_changes):
    """Reconstruct text from words and line change positions.

    Args:
        words: list of words
        line_changes: list of (position, count) tuples

    Returns:
        reconstructed text string (runs of spaces collapse to one; trailing
        newlines after the last word are not restored)
    """
    if not words:
        return ''

    changes_dict = dict(line_changes)
    result = []

    # Handle newlines before first word (position -1)
    if -1 in changes_dict:
        result.append('\n' * changes_dict[-1])

    for i, word in enumerate(words):
        result.append(word)
        if i < len(words) - 1:  # Not the last word
            if i in changes_dict:
                result.append('\n' * changes_dict[i])
            else:
                result.append(' ')

    return ''.join(result)
