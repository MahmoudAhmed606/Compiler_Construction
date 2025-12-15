"""Minimal helper used by the DSL project to highlight errors in source text.

Provides:
- string_with_arrows(text, pos_start, pos_end)
- highlight_error(text, pos_start, pos_end)

These functions expect pos_start and pos_end to be objects with attributes:
 - line (0-based line index)
 - col  (0-based column index)

"""

def string_with_arrows(text, pos_start, pos_end):
    
    if pos_start is None:
        return ''

    lines = text.splitlines()
    # safety: clamp line indices
    start_line = max(0, pos_start.line)
    end_line = start_line
    if pos_end is not None:
        end_line = max(start_line, pos_end.line)

    out_lines = []
    for ln in range(start_line, end_line + 1):
        line = lines[ln] if ln < len(lines) else ''
        # show the source line
        out_lines.append(line)
        # compute pointer range for this line
        if ln == start_line:
            start_col = max(0, pos_start.col)
        else:
            start_col = 0

        if pos_end is not None and ln == end_line:
            end_col = max(0, pos_end.col)
        else:
            end_col = len(line)

        # ensure pointer length at least 1 so it's visible
        pointer_len = max(1, end_col - start_col)
        pointer = ' ' * start_col + '^' * pointer_len
        out_lines.append(pointer)

    return '\n'.join(out_lines)

def highlight_error(text, pos_start, pos_end):
    """Compatibility helper used by the lexer/parser error classes.
    Returns a formatted snippet that shows where the error occurred.
    """
    return string_with_arrows(text, pos_start, pos_end)


__all__ = ['string_with_arrows', 'highlight_error']