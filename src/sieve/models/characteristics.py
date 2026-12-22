"""
sieve/models/characteristics.py

Named, human-readable characteristics of a code snippet, used by the
agent-authored code detector (sieve.models.agent_detector).

Every characteristic is a count, a rate or an average that can be explained in
a sentence ("comment lines" is the share of non-blank lines that are comment
lines, "name length" the average length of the distinct identifiers, and so
on). The detector's tree model turns them into points for or against
P(agent-authored), so each score can be explained by the characteristics that
moved it.

The values must match the ones the released tree models were trained on:
change nothing here without retraining and re-releasing the detector.

Usage:
    from sieve.models.characteristics import align, characteristics

    code = align(record.source_code, "Python")
    values = characteristics(code, "Python")   # {"comment lines": 0.12, ...}
"""

from __future__ import annotations

import re

# ── Lexer for Java, JavaScript and C++ ───────────────────────────────────────

_OPERATORS = [
    ">>>=", "<<=", ">>=", ">>>", "...", "===", "!==", "**=", "<=>", "->*", "&&=",
    "||=", "??=", "=>", "->", "::", "++", "--", "==", "!=", "<=", ">=", "&&", "||",
    "??", "?.", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "**", "<<",
]

_TOKEN = re.compile(
    r'(?P<raw>(?:u8|[uUL])?R"(?P<d>[^()\\\s]{0,16})\(.*?\)(?P=d)")'   # C++ raw string
    r'|(?P<tb>""".*?""")'                                              # text block
    r"|(?P<lc>//[^\n]*)"                                               # line comment
    r"|(?P<bc>/\*.*?(?:\*/|\Z))"                                       # block comment
    r'|(?P<s>"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\')'              # string or char
    r"|(?P<n>\.?\d(?:[eEpP][+-]|[\w.'])*)"                             # number
    r"|(?P<id>[^\W\d][\w$]*|[$#@][\w$]*)"                              # identifier
    r"|(?P<op>" + "|".join(map(re.escape, _OPERATORS)) + r")"          # operator
    r"|(?P<o>\S)",                                                     # anything else
    re.S,
)

_JS_REGEX = re.compile(r"/(?![*/\s])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/[a-z]*")

# After these JavaScript words a "/" starts a regular expression, not a division.
_JS_REGEX_AFTER = {
    "return", "typeof", "case", "in", "of", "delete", "void", "throw", "new",
    "else", "do", "await", "yield",
}


def _template_end(text: str, start: int) -> int:
    """End of the JavaScript template literal opening at `start`, nested ${ } included."""
    j, depth = start + 1, 0
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if depth == 0 and c == "`":
            return j + 1
        if depth == 0 and text.startswith("${", j):
            depth = 1
            j += 2
            continue
        if depth:
            if c == "`":
                j = _template_end(text, j)
                continue
            depth += (c == "{") - (c == "}")
        j += 1
    return len(text)


def _lex(text: str, language: str) -> list[tuple[str, str]]:
    """
    Split Java, JavaScript or C++ code into (kind, text) tokens.

    Kinds: "s" string, "n" number, "id" identifier, "op"/"o" operator or
    punctuation, "c" comment (its words only), "raw"/"tb" raw strings and
    text blocks.
    """
    tokens: list[tuple[str, str]] = []
    i, previous = 0, None
    js = language == "JavaScript"
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        if js and text[i] == "`":
            j = _template_end(text, i)
            token = " ".join(text[i:j].split())
            tokens.append(("s", token))
            previous = token
            i = j
            continue
        if js and text[i] == "/" and (
            previous is None or previous in _JS_REGEX_AFTER or previous[-1] in "(,=:[!&|?{};+-*%~^<>"
        ):
            match = _JS_REGEX.match(text, i)
            if match:
                tokens.append(("s", match[0]))
                previous = match[0]
                i = match.end()
                continue
        match = _TOKEN.match(text, i)
        kind, token = match.lastgroup, match[0]
        i = match.end()
        if kind == "d":
            kind = "raw"
        if kind in ("lc", "bc"):
            token = re.sub(r"^/[/*]+!?<?|\*+/$", "", token)
            token = " ".join(re.sub(r"(?m)^\s*\*+(?!/)", "", token).split())
            if re.search(r"\w", token):
                tokens.append(("c", token))
            continue
        if kind == "n" and language != "C++" and "'" in token:
            # A quote inside a number only belongs to it in C++ (1'000); elsewhere it starts a string.
            i -= len(token) - token.index("'")
            token = token[: token.index("'")]
        if js and kind == "s" and token[0] == "'":
            token = '"' + token[1:-1].replace("\\'", "'").replace('"', '\\"') + '"'
        if kind in ("raw", "tb"):
            token = " ".join(token.split())
        tokens.append((kind, token))
        previous = token
    return tokens


# ── Lexer for Python ─────────────────────────────────────────────────────────

_PY_TOKEN = re.compile(
    r"(?P<t>[rRbBuUfF]{0,2}(?:\"\"\"(?:\\.|[^\\])*?\"\"\"|'''(?:\\.|[^\\])*?'''))"   # triple-quoted
    r"|(?P<s>[rRbBuUfF]{0,2}(?:\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"        # string
    r"|(?P<c>#[^\n]*)"                                                              # comment
    r"|(?P<n>\d[\w.]*)"                                                             # number
    r"|(?P<i>[^\W\d]\w*)"                                                           # identifier
    r"|(?P<o>[^\w\s])",                                                             # operator
    re.S,
)

_PY_KINDS = {"t": "s", "s": "s", "n": "n", "i": "id", "o": "o"}


def _lex_python(code: str) -> tuple[list[tuple[str, str]], list[str], int]:
    """
    Split Python code into tokens, comments and documentation.

    Returns (tokens, comments, documentation lines). A triple-quoted string
    that starts its own line is documentation: it counts as a comment, and its
    lines count as documentation lines.
    """
    comments: list[str] = []
    tokens: list[tuple[str, str]] = []
    doc_lines = 0
    for match in _PY_TOKEN.finditer(code):
        kind = match.lastgroup
        if kind == "t" and re.search(r"(?:^|\n)[ ]*$", code[: match.start()]):
            doc_lines += match[0].count("\n") + 1
            comments.append(match[0].strip("rRuU\"' \n"))
        elif kind == "c":
            comments.append(match[0].lstrip("#!: "))
        else:
            tokens.append((_PY_KINDS[kind], match[0]))
    return tokens, comments, doc_lines


# ── Characteristics ──────────────────────────────────────────────────────────

# Language keywords and very common built-ins; they do not count as names.
_KEYWORDS = set(
    "if else elif for while do return break continue try except catch finally throw "
    "raise throws new delete class def function var let const static public private "
    "protected final void int float double bool boolean char long short string String "
    "None null nullptr true false True False self this import from as with in is not "
    "and or lambda yield async await auto struct template typename namespace using "
    "virtual override inline unsigned signed size_t std switch case default super "
    "extends implements instanceof typeof undefined pass global assert print len str "
    "list dict".split()
)

# Typographic dashes and quotes, arrows, maths symbols, box drawing and emoji.
_SYMBOLS = re.compile("[\u2010-\u2027\u2190-\u21ff\u2200-\u22ff\u2500-\u27bf\U0001f300-\U0001faff]")

# A comment that looks like code: ends in ; { or }, is a call, or is an assignment.
_CODE_LIKE = re.compile(r"[;{}]\s*$|^\w[\w.]*\(.*\)\s*;?$|^\w+ ?= ?\S")


def align(code: str, language: str) -> str:
    """
    Put the first line at column 0 and shift the rest with it.

    Records keep the indentation their code had in its file, so the same
    function can arrive indented or not; aligning first means where the code
    sat in its file does not change its characteristics. For a Java,
    JavaScript or C++ snippet whose first line has no indentation left, the
    last line (usually the closing brace) tells how far the body is indented.
    """
    lines = (
        code.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4).strip("\n").rstrip().split("\n")
    )
    shift = len(lines[0]) - len(lines[0].lstrip())
    if shift == 0 and language != "Python" and len(lines) > 1:
        shift = len(lines[-1]) - len(lines[-1].lstrip())
    rest = [line[min(shift, len(line) - len(line.lstrip())):].rstrip() for line in lines[1:]]
    return "\n".join([lines[0].lstrip()] + rest)


def characteristics(code: str, language: str) -> dict[str, float]:
    """
    The named characteristics of an aligned snippet (see align).

    `language` is one of "Python", "Java", "JavaScript" or "C++". Rates are
    per non-blank line unless the name says otherwise. Each language adds a few
    characteristics of its own (type hints for Python, `const` for
    JavaScript, and so on).
    """
    lines = code.split("\n")
    n = max(1, sum(bool(line.strip()) for line in lines))     # non-blank lines
    python = language == "Python"

    if python:
        tokens, comments, doc_lines = _lex_python(code)
    else:
        lexed = _lex(code, language)
        tokens = [t for t in lexed if t[0] != "c"]
        comments = [text for kind, text in lexed if kind == "c"]
        doc_lines = sum(m.count("\n") + 1 for m in re.findall(r"/\*\*.*?\*/", code, re.S))

    comment_marker = r"(?m)^\s*#" if python else r"(?m)^\s*//"
    own_line_comments = len(re.findall(comment_marker, code))
    end_of_line_comments = len(re.findall(r"(?m)\S[^\n\"']*?\s(?:#|//)\s", code)) if comments else 0

    names_used = [t for kind, t in tokens if kind == "id" and t not in _KEYWORDS and t[0] not in "@#"]
    names = set(names_used)
    name_words = [w for name in names for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)]

    texts = [t for _, t in tokens]
    joined = " ".join(texts)
    strings = [t for kind, t in tokens if kind == "s"]
    n_tokens = max(1, len(texts))
    comment_text = " ".join(comments)
    comment_words = [len(c.split()) for c in comments]

    def count(pattern: str) -> int:
        return len(re.findall(pattern, joined))

    def share(k: float, total: int) -> float:
        return k / max(1, total)

    indents = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    step = min([i for i in indents if i > 0] or [4]) or 4

    values = {
        "comment lines": own_line_comments / n,
        "comments at the end of a line": end_of_line_comments / n,
        "documentation lines": doc_lines / n,
        "words per comment": share(sum(comment_words), len(comment_words)),
        "comments starting with a capital": share(sum(c[:1].isupper() for c in comments), len(comments)),
        "comments ending with a full stop": share(sum(c.rstrip().endswith(".") for c in comments), len(comments)),
        "dashes, arrows or symbols in text": len(_SYMBOLS.findall(comment_text + " " + " ".join(strings))) / n,
        "TODO or FIXME": len(re.findall(r"(?i)\b(?:todo|fixme|xxx|hack)\b", comment_text)) / n,
        "commented-out code": sum(bool(_CODE_LIKE.search(c)) for c in comments) / n,
        "blank lines": (len(lines) - n) / len(lines),
        "average line length": sum(len(line.strip()) for line in lines) / n,
        "longest line": max(map(len, lines)),
        "deepest nesting": max(indents) / step,
        "name length": share(sum(map(len, names)), len(names)),
        "words per name": share(len(name_words), len(names)),
        "very short names": share(sum(len(name) <= 2 for name in names), len(names)),
        "reuse of the same names": share(len(names_used), len(names)),
        "error handling": count(r"\b(?:try|except|catch|finally)\b") / n,
        "raising errors": count(r"\b(?:raise|throw)\b") / n,
        "checks for missing values": count(r"\b(?:None|null|nullptr|undefined|empty|isEmpty)\b") / n,
        "returns": count(r"\breturn\b") / n,
        "conditions": count(r"\b(?:if|elif|switch|case)\b|\?") / n,
        "loops": count(r"\b(?:for|while)\b") / n,
        "logging or printing": count(r"(?i)\b(?:log\w*|print\w*|console|cout|cerr|fprintf|debug|warn\w*)\b") / n,
        "text strings": len(strings) / n,
        "length of text strings": share(sum(map(len, strings)), len(strings)),
        "plain numbers": sum(kind == "n" and t not in ("0", "1") for kind, t in tokens) / n,
        "calls": count(r"[\w$]+ \(") / n,
        "chained calls": count(r"\) (?:\.|->) \w") / n,
        "variety of tokens": len(set(texts)) / n_tokens ** 0.5,
        "length in lines": n,
    }

    if python:
        percent_formatting = sum(
            1 for i in range(1, len(tokens)) if tokens[i][1] == "%" and tokens[i - 1][0] == "s"
        )
        values.update({
            "type hints": (count(r"\w+ : \w") + count(r"- > \w")) / n,
            "f-strings": sum(bool(re.match(r"[rR]?[fF]", s)) for s in strings) / n,
            "old string formatting": (count(r"\. format \(") + percent_formatting) / n,
            "underscore-prefixed names": share(sum(x[0] == "_" and x[:2] != "__" for x in names), len(names)),
        })
    elif language == "JavaScript":
        values.update({
            "var instead of let or const": count(r"\bvar\b") / n,
            "const": count(r"\bconst\b") / n,
            "arrow functions": texts.count("=>") / n,
            "template strings": sum(s[0] == "`" for s in strings) / n,
            "async and await": count(r"\b(?:async|await)\b") / n,
            "optional chaining or ??": sum(t in ("?.", "??") for t in texts) / n,
        })
    elif language == "Java":
        values.update({
            "final": count(r"\bfinal\b") / n,
            "lambdas and method references": sum(t in ("->", "::") for t in texts) / n,
            "annotations": len(re.findall(r"(?m)^\s*@\w", code)) / n,
            "var and switch arrows": count(r"\bvar\b") / n,
        })
    elif language == "C++":
        values.update({
            "auto": count(r"\bauto\b") / n,
            "std:: use": count(r"\bstd ::") / n,
            "const": count(r"\bconst\b") / n,
            "casts": count(r"\w+_cast\b") / n,
            "raw pointers": texts.count("->") / n,
            "braces on their own line": len(re.findall(r"(?m)^\s*\{\s*$", code)) / n,
        })
    return values
