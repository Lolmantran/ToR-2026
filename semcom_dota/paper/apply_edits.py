"""Apply text replacements to the paper source (_content.js), where a sentence is split across
concatenated JS string literals ('...' + '...', `...` + `...`) and may contain ${...} expressions.

    python paper/apply_edits.py edits.txt      # edits: blocks "OLD\n=>\nNEW\n----"

OLD is matched word by word, allowing any string-literal break between words; a ${...}
expression in OLD (written as {{expr}}) must match exactly. NEW is written into the first
fragment and the rest of the matched span is removed, so NEW may also contain ${...}.
Reports every edit that does not match exactly once.
"""
import re, sys

SRC = r'D:\Study\ToR 2026\semcom_dota\paper\_content.js'
BREAK = r"(?:\s+|['`]\s*\n\s*\+\s*['`])+"          # whitespace or a literal break


def pattern(old):
    toks = re.split(r'(\s+)', old.strip())
    parts = []
    for t in toks:
        if not t or t.isspace():
            continue
        parts.append(re.escape(t))
    return BREAK.join(parts)


def main():
    s = open(SRC, encoding='utf-8').read()
    blocks = [b.strip('\n') for b in open(sys.argv[1], encoding='utf-8').read().split('\n----') if b.strip()]
    ok = bad = 0
    for b in blocks:
        old, new = [x.strip('\n') for x in b.split('\n=>\n')]
        rx = re.compile(pattern(old))
        hits = list(rx.finditer(s))
        if len(hits) != 1:
            print(f'[{len(hits)} matches] {old[:90]}'); bad += 1
            continue
        m = hits[0]
        span = s[m.start():m.end()]
        if re.search(r"['`]\s*\n\s*\+\s*['`]", span):
            # keep the literal structure: put NEW in place, close/open the same quote kinds around breaks
            first_q = re.search(r"(['`])\s*\n\s*\+\s*(['`])", span)
            q_close, q_open = first_q.group(1), first_q.group(2)
            if q_close != q_open:
                print(f'[mixed quotes, skipped] {old[:90]}'); bad += 1
                continue
        new = new.replace("'", '’')           # an apostrophe would close a '...' literal
        s = s[:m.start()] + new + s[m.end():]
        ok += 1
    open(SRC, 'w', encoding='utf-8').write(s)
    print(f'applied {ok}, not applied {bad}')


if __name__ == '__main__':
    main()
