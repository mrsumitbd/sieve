"""
core/extraction.py

Tree-sitter based AST extraction for functions and classes.
Supports Python, Java, and JavaScript.

Reuses the concept from OpenClassGen's extract_skeleton() but:
- Uses tree-sitter instead of Python's ast module for language agnosticism
- Extracts both functions and classes in a single pass
- Captures richer metadata (line numbers, docstrings, decorators, parameters)
"""

import logging
import os
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)


# ─── Data Structures ────────────────────────────────────────────────────────

@dataclass
class FunctionRecord:
    """CodeSearchNet-style function record."""
    repo: str
    file_path: str
    language: str
    func_name: str
    parameters: list[str]
    return_annotation: Optional[str]
    docstring: Optional[str]
    source_code: str          # Full function body
    signature: str            # def line + docstring + pass (no body)
    used_imports: list[str]   # Import statements whose names are referenced in this function
    start_line: int
    end_line: int
    start_byte: int           # Offset of the first byte of the source text in the file (0-based)
    end_byte: int             # Offset just past its last byte: file[start_byte:end_byte]
    is_method: bool           # True if inside a class
    parent_class: Optional[str]
    decorators: list[str]
    agent_score: Optional[float] = None   # P(agent-authored), from sieve.models.agent_detector; None if not scored
    agent_score_truncated: Optional[bool] = None  # True if the deep model saw only the first 508 code tokens; None if not scored
    agent_score_reasons: Optional[list] = None    # Strongest characteristics behind agent_score: [{"characteristic", "value", "points"}]
    agent_score_deep_model: Optional[float] = None  # Points from the deep model, not explained by the characteristics
    ast_depth: Optional[int] = None     # Max depth of the parse tree
    ast_num_nodes: Optional[int] = None # Total node count
    ast_node_types: Optional[dict] = None  # Node type → count
    ast: Optional[dict] = None          # Full AST as nested JSON (opt-in)
    contains_jsx: Optional[bool] = None # JavaScript: whether the source text contains JSX; None for other languages
    commit_sha: Optional[str] = None    # Git commit SHA at extraction time (for GitHub permalink)
    commit_swhid: Optional[str] = None  # Software Heritage ID of that commit: swh:1:rev:<commit_sha>
    blob_sha: Optional[str] = None      # Git blob hash of the source file as stored at commit_sha
    # ── Code metrics (sieve.core.metrics) ────────────────────────────────────
    loc: Optional[int] = None                    # Total lines of code
    sloc: Optional[int] = None                   # Source lines of code (non-blank, non-comment)
    lloc: Optional[int] = None                   # Logical lines of code (statements)
    comments: Optional[int] = None               # Comment lines
    multi: Optional[int] = None                  # Multi-line string/comment lines
    blank: Optional[int] = None                  # Blank lines
    comment_ratio: Optional[float] = None        # Ratio of comment lines to LOC
    cyclomatic_complexity: Optional[int] = None  # McCabe cyclomatic complexity
    max_nesting_depth: Optional[int] = None      # Maximum control flow nesting depth
    h1: Optional[int] = None                     # Halstead: distinct operators
    h2: Optional[int] = None                     # Halstead: distinct operands
    N1: Optional[int] = None                     # Halstead: total operators
    N2: Optional[int] = None                     # Halstead: total operands
    vocabulary: Optional[int] = None             # Halstead: vocabulary (h1 + h2)
    halstead_length: Optional[int] = None        # Halstead: length (N1 + N2)
    calculated_length: Optional[float] = None    # Halstead: calculated length
    volume: Optional[float] = None               # Halstead: volume
    difficulty: Optional[float] = None           # Halstead: difficulty
    effort: Optional[float] = None               # Halstead: effort
    time: Optional[float] = None                 # Halstead: estimated programming time (seconds)
    bugs: Optional[float] = None                 # Halstead: estimated bugs
    maintainability_index: Optional[float] = None  # Maintainability Index (0-100)


@dataclass
class ClassRecord:
    """OpenClassEval-style class record."""
    repo: str
    file_path: str
    language: str
    class_name: str
    parent_classes: list[str]
    docstring: Optional[str]
    source_code: str          # Full class body
    skeleton: str             # Class skeleton (signatures + docstrings + pass)
    used_imports: list[str]   # Import statements whose names are referenced in this class
    method_names: list[str]
    method_count: int
    has_constructor: bool
    decorators: list[str]
    start_line: int
    end_line: int
    start_byte: int           # Offset of the first byte of the source text in the file (0-based)
    end_byte: int             # Offset just past its last byte: file[start_byte:end_byte]
    agent_score: Optional[float] = None   # P(agent-authored), from sieve.models.agent_detector; None if not scored
    agent_score_truncated: Optional[bool] = None  # True if the deep model saw only the first 508 code tokens; None if not scored
    agent_score_reasons: Optional[list] = None    # Strongest characteristics behind agent_score: [{"characteristic", "value", "points"}]
    agent_score_deep_model: Optional[float] = None  # Points from the deep model, not explained by the characteristics
    ast_depth: Optional[int] = None     # Max depth of the parse tree
    ast_num_nodes: Optional[int] = None # Total node count
    ast_node_types: Optional[dict] = None  # Node type → count
    ast: Optional[dict] = None          # Full AST as nested JSON (opt-in)
    contains_jsx: Optional[bool] = None # JavaScript: whether the source text contains JSX; None for other languages
    commit_sha: Optional[str] = None    # Git commit SHA at extraction time (for GitHub permalink)
    commit_swhid: Optional[str] = None  # Software Heritage ID of that commit: swh:1:rev:<commit_sha>
    blob_sha: Optional[str] = None      # Git blob hash of the source file as stored at commit_sha
    # ── Code metrics (sieve.core.metrics) ────────────────────────────────────
    loc: Optional[int] = None                    # Total lines of code
    sloc: Optional[int] = None                   # Source lines of code (non-blank, non-comment)
    lloc: Optional[int] = None                   # Logical lines of code (statements)
    comments: Optional[int] = None               # Comment lines
    multi: Optional[int] = None                  # Multi-line string/comment lines
    blank: Optional[int] = None                  # Blank lines
    comment_ratio: Optional[float] = None        # Ratio of comment lines to LOC
    cyclomatic_complexity: Optional[int] = None  # McCabe cyclomatic complexity
    max_nesting_depth: Optional[int] = None      # Maximum control flow nesting depth
    h1: Optional[int] = None                     # Halstead: distinct operators
    h2: Optional[int] = None                     # Halstead: distinct operands
    N1: Optional[int] = None                     # Halstead: total operators
    N2: Optional[int] = None                     # Halstead: total operands
    vocabulary: Optional[int] = None             # Halstead: vocabulary (h1 + h2)
    halstead_length: Optional[int] = None        # Halstead: length (N1 + N2)
    calculated_length: Optional[float] = None    # Halstead: calculated length
    volume: Optional[float] = None               # Halstead: volume
    difficulty: Optional[float] = None           # Halstead: difficulty
    effort: Optional[float] = None               # Halstead: effort
    time: Optional[float] = None                 # Halstead: estimated programming time (seconds)
    bugs: Optional[float] = None                 # Halstead: estimated bugs
    maintainability_index: Optional[float] = None  # Maintainability Index (0-100)


# ─── Tree-sitter Setup ───────────────────────────────────────────────────────

_PARSERS: dict = {}


def _get_parser(language: str):
    """Lazy-load and cache tree-sitter parsers per language."""
    if language in _PARSERS:
        return _PARSERS[language]

    try:
        from tree_sitter import Language as TSLanguage, Parser

        if language == "Python":
            import tree_sitter_python as tspython
            lang = TSLanguage(tspython.language())
        elif language == "Java":
            import tree_sitter_java as tsjava
            lang = TSLanguage(tsjava.language())
        elif language == "JavaScript":
            import tree_sitter_javascript as tsjavascript
            lang = TSLanguage(tsjavascript.language())
        elif language == "C++":
            import tree_sitter_cpp as tscpp
            lang = TSLanguage(tscpp.language())
        else:
            raise ValueError(f"Unsupported language: {language}")

        parser = Parser(lang)
        _PARSERS[language] = (parser, lang)
        return parser, lang

    except ImportError as e:
        raise ImportError(
            f"tree-sitter grammar for {language} not installed. "
            f"Run: pip install tree-sitter-{language.lower()}"
        ) from e


# ─── Reading Files ───────────────────────────────────────────────────────────

def _decode_source(raw: bytes) -> str:
    """The text of a source file: UTF-8, invalid bytes replaced by U+FFFD, line endings as \\n."""
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


_LINE_END_RE = re.compile(rb"\r\n|\r|\n")


class _FileOffsets:
    """
    Maps byte offsets in the parsed text to byte offsets in the file on disk.

    Extraction parses _decode_source(raw) encoded as UTF-8. That differs from
    the file where \\r\\n became \\n and where an invalid byte sequence became
    U+FFFD (3 bytes), so tree-sitter's offsets drift from the file's. A line
    break is never part of an invalid sequence, so each line can be mapped on
    its own.
    """

    def __init__(self, raw: bytes, source: str):
        self._raw = raw
        self._identical = raw == source.encode("utf-8")
        if self._identical:
            return
        self._raw_lines: list[tuple[int, int]] = []   # (start, end) in the file, line ending excluded
        start = 0
        for match in _LINE_END_RE.finditer(raw):
            self._raw_lines.append((start, match.start()))
            start = match.end()
        self._raw_lines.append((start, len(raw)))
        self._parsed_starts: list[int] = []           # start of each line in the parsed text
        start = 0
        for line in source.split("\n"):
            self._parsed_starts.append(start)
            start += len(line.encode("utf-8")) + 1

    def in_file(self, offset: int) -> int:
        """The file offset of a character boundary given as an offset in the parsed text."""
        if self._identical:
            return offset
        row = bisect_right(self._parsed_starts, offset) - 1
        column = offset - self._parsed_starts[row]
        position, end = self._raw_lines[row]
        while True:
            try:
                self._raw[position:end].decode("utf-8")
                return position + column
            except UnicodeDecodeError as e:
                if column <= e.start:
                    return position + column
                column -= e.start + len("\ufffd".encode("utf-8"))
                position += e.end


# ─── Generic Utilities ───────────────────────────────────────────────────────

def _node_text(node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _node_to_ast_dict(node, source_bytes: bytes, max_depth: int, depth: int = 0) -> dict:
    """Recursively convert a tree-sitter node to a JSON-serializable dict."""
    is_leaf = len(node.children) == 0
    text = node.text.decode("utf-8", errors="replace") if is_leaf else None
    if text and len(text) > 80:
        text = text[:77] + "..."
    result = {
        "type":     node.type,
        "text":     text,
        "children": [],
    }
    if depth < max_depth:
        for child in node.children:
            result["children"].append(
                _node_to_ast_dict(child, source_bytes, max_depth, depth + 1)
            )
    return result


def _compute_ast_features(
    source: str,
    language: str,
    include_full_ast: bool = False,
) -> tuple[Optional[int], Optional[int], Optional[dict], Optional[dict]]:
    """
    Parse source code and return AST-derived features.

    Returns:
        (ast_depth, ast_num_nodes, ast_node_types, ast_json)
        ast_json is None unless include_full_ast=True
    """
    try:
        source_bytes = source.encode("utf-8")
        result = _get_parser(language)
        if result is None:
            return None, None, None, None
        parser, _ = result
        tree = parser.parse(source_bytes)
        root = tree.root_node

        depth_counter = [0]
        node_types: dict[str, int] = {}
        num_nodes = [0]

        def _walk(node, depth):
            num_nodes[0] += 1
            if depth > depth_counter[0]:
                depth_counter[0] = depth
            nt = node.type
            node_types[nt] = node_types.get(nt, 0) + 1
            for child in node.children:
                _walk(child, depth + 1)

        _walk(root, 0)

        ast_json = None
        if include_full_ast:
            ast_json = _node_to_ast_dict(root, source_bytes, max_depth=999)

        return depth_counter[0], num_nodes[0], node_types, ast_json

    except Exception:
        return None, None, None, None



def _clean_indentation(snippet: str) -> str:
    """
    Normalizes indentation of extracted code snippets.

    Tree-sitter gives us node text starting at the first token (e.g. the `def`
    keyword), so the first line has zero leading spaces even for methods.
    The body lines still carry their absolute indentation from the source file:
      - Top-level function body: 4 spaces  (correct, leave unchanged)
      - Method body inside a class: 8 spaces (strip 4 → normalize to 4)
      - Method inside nested class: 12 spaces (strip 8 → normalize to 4)

    Strategy: if the minimum body indentation exceeds 4 spaces, strip the
    excess (min_indent - 4) so the body is always at one standard indent level.
    Code that is already at 4-space (or 2-space) indentation is left unchanged.
    """
    lines = snippet.split("\n")
    if len(lines) <= 1:
        return snippet
    body_lines = [l for l in lines[1:] if l.strip()]
    if not body_lines:
        return snippet
    min_indent = min(len(l) - len(l.lstrip()) for l in body_lines)
    if min_indent <= 4:
        # Already at sensible indentation — top-level function or 2-space style
        return snippet
    strip_n = min_indent - 4
    stripped_body = [
        l[strip_n:] if len(l) >= strip_n else l
        for l in lines[1:]
    ]
    return lines[0] + "\n" + "\n".join(stripped_body)


# ─── Definition Walks ────────────────────────────────────────────────────────
#
# One parse-only walk per language decides WHICH tree-sitter nodes are functions
# and classes. It reads no metrics and builds no records. Both passes consume it:
#
#   Pass 2  extract_from_file -> _extract_<lang>   turns each _Definition into a record
#   Pass 1  count_repo_contents                    counts the _Definitions
#
# so what Pass 1 counts is, by construction, what Pass 2 extracts. The rules of
# each walk (what it descends into, what it stops at, the depth guard, forward
# declarations, ...) are the extractor's long-standing behavior, moved here
# unchanged; they are not a description of the language. For example the
# JavaScript walk finds function declarations, class methods and arrow functions
# bound by const/let/var, but not function expressions, callbacks, object-literal
# methods or arrows nested inside another function, because the extractor never
# produced records for those.

# The walks stop descending past this depth (a guard against pathological nesting).
_MAX_WALK_DEPTH = 200


@dataclass(frozen=True, slots=True)
class _Definition:
    """A function or class node found by a walk, plus the context the walk had at that point."""
    kind: str                       # "function" or "class"
    node: object                    # the tree-sitter node the record is built from
    parent_class: Optional[str] = None   # name of the enclosing class, if the walk was inside one
    decorator_nodes: tuple = ()     # Python: decorator nodes of a decorated_definition
    source_node: object = None      # Python: the decorated_definition wrapping `node`, else `node`


def _python_class_name(node, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    return _node_text(name_node, source_bytes) if name_node else "unknown"


def _java_class_name(node, source_bytes: bytes) -> str:
    name_node = next((c for c in node.children if c.type == "identifier"), None)
    return _node_text(name_node, source_bytes) if name_node else "unknown"


def _js_class_name(node, source_bytes: bytes) -> str:
    name_node = next((c for c in node.children if c.type == "identifier"), None)
    return _node_text(name_node, source_bytes) if name_node else "unknown"


def _cpp_class_name(node, source_bytes: bytes) -> str:
    name_node = next((c for c in node.children if c.type == "type_identifier"), None)
    if name_node is None:
        # Template specializations (`class Array<T, N> { ... }`) wrap
        # the name one level deeper: template_type -> type_identifier,
        # rather than a direct-child type_identifier.
        template_type_node = next((c for c in node.children if c.type == "template_type"), None)
        if template_type_node is not None:
            name_node = next(
                (c for c in template_type_node.children if c.type == "type_identifier"), None
            )
    return _node_text(name_node, source_bytes) if name_node else "unknown"


def _walk_python(root, source_bytes: bytes) -> list[_Definition]:
    found: list[_Definition] = []

    def walk(node, parent_class: Optional[str] = None, decorator_nodes: tuple = (), _depth: int = 0,
             source_node=None):
        if _depth > _MAX_WALK_DEPTH:
            return
        # source_node is the node whose text span should become `source_code`.
        # It differs from `node` only when `node` is the inner definition of a
        # decorated_definition — in that case source_node is the outer
        # decorated_definition, so the decorator line(s) are not silently
        # dropped from the extracted source. Defaults to `node` itself.
        if source_node is None:
            source_node = node

        if node.type == "decorated_definition":
            # Collect the decorators, then recurse into the inner definition
            decorators = tuple(child for child in node.children if child.type == "decorator")
            inner = next(
                (child for child in node.children
                 if child.type in ("function_definition", "async_function_definition", "class_definition")),
                None,
            )
            if inner:
                walk(inner, parent_class=parent_class, decorator_nodes=decorators, _depth=_depth + 1,
                     source_node=node)
            return

        if node.type in ("function_definition", "async_function_definition"):
            found.append(_Definition("function", node, parent_class, decorator_nodes, source_node))
            for child in node.children:
                walk(child, parent_class, _depth=_depth + 1)

        elif node.type == "class_definition":
            found.append(_Definition("class", node, parent_class, decorator_nodes, source_node))
            class_name = _python_class_name(node, source_bytes)
            for child in node.children:
                if child.type == "block":
                    for item in child.children:
                        walk(item, parent_class=class_name, _depth=_depth + 1)
        else:
            for child in node.children:
                walk(child, parent_class, _depth=_depth + 1)

    walk(root)
    return found


def _walk_java(root, source_bytes: bytes) -> list[_Definition]:
    found: list[_Definition] = []

    def walk(node, parent_class: Optional[str] = None, _depth: int = 0):
        if _depth > _MAX_WALK_DEPTH:
            return
        if node.type == "class_declaration":
            found.append(_Definition("class", node, parent_class))
            class_name = _java_class_name(node, source_bytes)
            # Walk class body for methods
            for child in node.children:
                if child.type == "class_body":
                    for item in child.children:
                        walk(item, parent_class=class_name, _depth=_depth + 1)

        elif node.type in ("method_declaration", "constructor_declaration"):
            found.append(_Definition("function", node, parent_class))

        else:
            for child in node.children:
                walk(child, parent_class, _depth=_depth + 1)

    walk(root)
    return found


def _walk_js(root, source_bytes: bytes) -> list[_Definition]:
    found: list[_Definition] = []

    def walk(node, parent_class: Optional[str] = None, _depth: int = 0):
        if _depth > _MAX_WALK_DEPTH:
            return
        if node.type == "class_declaration":
            found.append(_Definition("class", node, parent_class))
            class_name = _js_class_name(node, source_bytes)
            # Walk class body for methods
            for child in node.children:
                if child.type == "class_body":
                    for item in child.children:
                        walk(item, parent_class=class_name, _depth=_depth + 1)

        elif node.type in ("function_declaration", "method_definition"):
            found.append(_Definition("function", node, parent_class))

        elif node.type in ("lexical_declaration", "variable_declaration"):
            # const/let/var arrowFunc = (x) => x * 2
            for child in node.children:
                if child.type == "variable_declarator":
                    arrow = next(
                        (c for c in child.children if c.type == "arrow_function"), None
                    )
                    if arrow:
                        found.append(_Definition("function", arrow, parent_class))

        else:
            for child in node.children:
                walk(child, parent_class, _depth=_depth + 1)

    walk(root)
    return found


def _walk_cpp(root, source_bytes: bytes) -> list[_Definition]:
    found: list[_Definition] = []

    def walk(node, parent_class: Optional[str] = None, _depth: int = 0):
        if _depth > _MAX_WALK_DEPTH:
            return
        if node.type == "class_specifier":
            # Skip forward declarations — they have no body (field_declaration_list)
            has_body = any(c.type == "field_declaration_list" for c in node.children)
            if not has_body:
                return

            found.append(_Definition("class", node, parent_class))
            class_name = _cpp_class_name(node, source_bytes)

            # Walk into class body for methods
            for child in node.children:
                if child.type == "field_declaration_list":
                    for item in child.children:
                        # Templated methods (`template<class T> operator T*() ...`)
                        # are wrapped in template_declaration; unwrap it.
                        walk_item = item
                        if item.type == "template_declaration":
                            walk_item = next(
                                (c for c in item.children if c.type == "function_definition"),
                                None,
                            )
                        if walk_item is not None:
                            walk(walk_item, parent_class=class_name, _depth=_depth + 1)

        elif node.type == "function_definition":
            found.append(_Definition("function", node, parent_class))

        elif node.type == "template_declaration":
            # Templates wrap function_definition or class_specifier — walk into them
            for child in node.children:
                if child.type in ("function_definition", "class_specifier"):
                    walk(child, parent_class, _depth=_depth + 1)

        elif node.type == "namespace_definition":
            # Walk into namespaces transparently
            for child in node.children:
                if child.type == "declaration_list":
                    for item in child.children:
                        walk(item, parent_class, _depth=_depth + 1)

        else:
            for child in node.children:
                walk(child, parent_class, _depth=_depth + 1)

    walk(root)
    return found


_WALKS = {
    "Python": _walk_python,
    "Java": _walk_java,
    "JavaScript": _walk_js,
    "C++": _walk_cpp,
}


def _find_definitions(language: str, root, source_bytes: bytes) -> list[_Definition]:
    """The functions and classes of a parsed file, in source order (a class before its methods)."""
    try:
        walk = _WALKS[language]
    except KeyError:
        raise ValueError(f"Unsupported language: {language}") from None
    return walk(root, source_bytes)


def _parse_definitions(source: str, language: str) -> list[_Definition]:
    """Parse source and return its definitions: all that Pass 1 needs, nothing Pass 2 builds."""
    parser, _ = _get_parser(language)
    source_bytes = source.encode("utf-8")
    return _find_definitions(language, parser.parse(source_bytes).root_node, source_bytes)


# ─── Python Extraction ───────────────────────────────────────────────────────

def _strip_python_string_literal(raw: str) -> str:
    """
    Strip a Python string literal's prefix (any combination of r/R/b/B/f/F/u/U,
    e.g. r, rb, Rb, f) and its quote characters (triple or single), regardless
    of quote style. Plain str.strip(...) with a quote-character set only
    strips quote characters from each end, so it silently leaves a leading
    prefix letter (e.g. 'r') and its adjacent quotes untouched for
    raw/byte/f-strings -- this is a replacement for that broken pattern.
    """
    raw = raw.strip()
    prefix_len = 0
    while prefix_len < len(raw) and raw[prefix_len].isalpha():
        prefix_len += 1
    prefix, body = raw[:prefix_len], raw[prefix_len:]
    # Guard: only recognized Python string-prefix letters; otherwise this
    # wasn't actually a prefixed literal and we should not strip anything.
    if prefix and not set(prefix.lower()) <= set("rbfu"):
        return raw
    for quote in ('"""', "'''", '"', "'"):
        if body.startswith(quote) and body.endswith(quote) and len(body) >= 2 * len(quote):
            return body[len(quote):-len(quote)]
    return body


def _extract_python_docstring(node, source_bytes: bytes) -> Optional[str]:
    """Extract docstring from the first statement of a function/class body."""
    for child in node.children:
        if child.type == "block":
            for stmt in child.children:
                if stmt.type == "expression_statement":
                    for sub in stmt.children:
                        if sub.type == "string":
                            raw = _node_text(sub, source_bytes)
                            return _strip_python_string_literal(raw).strip()
            break
    return None


def _build_python_skeleton(class_node, source_bytes: bytes) -> str:
    """
    Rebuild class skeleton: class signature + method signatures + docstrings + pass.
    Mirrors the logic from OpenClassGen's extract_skeleton() but operates on tree-sitter nodes.
    """
    lines = []
    class_text = _node_text(class_node, source_bytes)

    # Class signature line
    sig_end = class_text.index(":") + 1
    class_sig = class_text[:sig_end].split("\n")[0]
    lines.append(class_sig)

    # Class docstring
    class_doc = _extract_python_docstring(class_node, source_bytes)
    if class_doc:
        lines.append(f'    """{class_doc}"""')
    lines.append("")

    # Method signatures
    for child in class_node.children:
        if child.type == "block":
            for item in child.children:
                if item.type in ("function_definition", "async_function_definition", "decorated_definition"):
                    func_node = item
                    if item.type == "decorated_definition":
                        for sub in item.children:
                            if sub.type in ("function_definition", "async_function_definition"):
                                func_node = sub
                                break
                        # Include decorators in skeleton
                        for sub in item.children:
                            if sub.type == "decorator":
                                lines.append(f"    {_node_text(sub, source_bytes)}")

                    # Reconstruct signature from named fields to avoid
                    # choking on colons inside type annotations (e.g. x: int)
                    name_node = func_node.child_by_field_name("name")
                    params_node = func_node.child_by_field_name("parameters")
                    ret_node = func_node.child_by_field_name("return_type")
                    func_name_str = _node_text(name_node, source_bytes) if name_node else "unknown"
                    params_str = _node_text(params_node, source_bytes) if params_node else "()"
                    ret_str = f" -> {_node_text(ret_node, source_bytes)}" if ret_node else ""
                    is_async = any(c.type == "async" for c in func_node.children)
                    prefix = "async def " if is_async else "def "
                    func_sig = f"{prefix}{func_name_str}{params_str}{ret_str}:"
                    lines.append(f"    {func_sig.lstrip()}")

                    func_doc = _extract_python_docstring(func_node, source_bytes)
                    if func_doc:
                        lines.append(f'        """{func_doc}"""')
                    lines.append("        pass")
                    lines.append("")
    # If the class has no methods at all (e.g. Enum, dataclass with only
    # assignments), the body would be empty — add pass to keep it valid Python
    has_any_method = any(
        child.type in ("function_definition", "async_function_definition", "decorated_definition")
        for block in class_node.children if block.type == "block"
        for child in block.children
    )
    if not has_any_method:
        lines.append("    pass")

    return "\n".join(lines)


def _build_python_function_signature(func_node, source_bytes: bytes) -> str:
    """
    Build a function signature stub: def line + docstring (if any) + pass.
    Mirrors the method-level logic in _build_python_skeleton.
    """
    name_node = func_node.child_by_field_name("name")
    params_node = func_node.child_by_field_name("parameters")
    ret_node = func_node.child_by_field_name("return_type")

    func_name_str = _node_text(name_node, source_bytes) if name_node else "unknown"
    params_str = _node_text(params_node, source_bytes) if params_node else "()"
    ret_str = f" -> {_node_text(ret_node, source_bytes)}" if ret_node else ""
    is_async = func_node.type == "async_function_definition" or any(
        c.type == "async" for c in func_node.children
    )
    prefix = "async def " if is_async else "def "
    sig_line = f"{prefix}{func_name_str}{params_str}{ret_str}:"

    lines = [sig_line]
    docstring = _extract_python_docstring(func_node, source_bytes)
    if docstring:
        lines.append(f'    """{docstring}"""')
    lines.append("    pass")
    return "\n".join(lines)


def _collect_python_imports(root, source_bytes: bytes) -> list[tuple[str, list[str]]]:
    """
    Walk top-level nodes and collect all import statements.

    Returns a list of (statement_text, [names_introduced]) tuples.
    Names introduced are the identifiers that end up in the module namespace
    and that might be referenced inside functions/classes.

    Examples:
      import os                       → ("import os", ["os"])
      import os.path                  → ("import os.path", ["os"])
      import numpy as np              → ("import numpy as np", ["np"])
      from pathlib import Path        → ("from pathlib import Path", ["Path"])
      from typing import List, Dict   → ("from typing import List, Dict", ["List", "Dict"])
      from . import utils             → ("from . import utils", ["utils"])
    """
    results: list[tuple[str, list[str]]] = []

    for node in root.children:
        if node.type == "import_statement":
            stmt_text = _node_text(node, source_bytes)
            names = []
            for child in node.children:
                if child.type == "dotted_name":
                    # import os.path → "os" is what enters the namespace
                    names.append(_node_text(child, source_bytes).split(".")[0])
                elif child.type == "aliased_import":
                    # import numpy as np → "np"
                    alias = child.child_by_field_name("alias")
                    if alias:
                        names.append(_node_text(alias, source_bytes))
                    else:
                        name_part = child.child_by_field_name("name")
                        if name_part:
                            names.append(_node_text(name_part, source_bytes).split(".")[0])
            if names:
                results.append((stmt_text, names))

        elif node.type == "import_from_statement":
            stmt_text = _node_text(node, source_bytes)
            names = []
            # Children after "from X import" are the imported names
            importing = False
            for child in node.children:
                if child.type == "import":
                    importing = True
                    continue
                if importing:
                    if child.type == "dotted_name":
                        names.append(_node_text(child, source_bytes))
                    elif child.type == "aliased_import":
                        alias = child.child_by_field_name("alias")
                        if alias:
                            names.append(_node_text(alias, source_bytes))
                        else:
                            name_part = child.child_by_field_name("name")
                            if name_part:
                                names.append(_node_text(name_part, source_bytes))
                    elif child.type == "wildcard_import":
                        # from x import * — include unconditionally
                        names.append("*")
            if names:
                results.append((stmt_text, names))

    return results


_COMMENT_STRING_RE = re.compile(
    r'"""[\s\S]*?"""'      # Python triple double-quoted string/docstring
    r"|'''[\s\S]*?'''"     # Python triple single-quoted string/docstring
    r'|"(?:[^"\\]|\\.)*"'  # double-quoted string literal (any of the 4 languages)
    r"|'(?:[^'\\]|\\.)*'"  # single-quoted string / char literal
    r'|//[^\n]*'           # line comment (Java/JS/C++)
    r'|/\*[\s\S]*?\*/'     # block comment (Java/JS/C++)
    r'|#[^\n]*'            # line comment (Python)
)


def _strip_comments_and_string_literals(text: str) -> str:
    """
    Best-effort removal of comments and string/char literal contents across
    the languages SIEVE supports, so import/include-usage matching does not
    fire on identifier-like text that only happens to appear inside a
    docstring, comment, or string literal (e.g. the word "re" inside a
    docstring falsely counted as a use of `import re`).

    This is a lightweight regex pass, not a real tokenizer, so it can still
    be fooled by unusual cases (e.g. a real reference embedded inside an
    f-string expression, such as f"{re.escape(x)}", is stripped along with
    the rest of the string and would no longer count as a use). It trades a
    narrow false-negative risk for removing the much more common
    false-positive pattern documented in validation.
    """
    return _COMMENT_STRING_RE.sub(" ", text)


def _filter_used_imports(
    imports: list[tuple[str, list[str]]],
    source_code: str,
) -> list[str]:
    """
    Return import statement strings whose introduced names appear as whole
    tokens in source_code.  Uses word-boundary regex to avoid false positives
    (e.g. 'os' matching inside 'cosmos'). Comments and string/docstring
    contents are stripped first, and a name preceded by '.' (i.e. used as an
    attribute/method access on some other object, like `mydict.copy()`) does
    not count as a use of an import of the same name.
    Wildcard imports (from x import *) are always included.
    """
    used = []
    code_only = _strip_comments_and_string_literals(source_code)
    for stmt_text, names in imports:
        if "*" in names:
            used.append(stmt_text)
            continue
        for name in names:
            if re.search(rf"(?<!\.)\b{re.escape(name)}\b", code_only):
                used.append(stmt_text)
                break
    return used


def _extract_python(source: str, file_path: str, repo: str) -> tuple[list[FunctionRecord], list[ClassRecord]]:
    parser, _ = _get_parser("Python")
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    # Collect all file-level imports once — used to annotate every record
    file_imports = _collect_python_imports(root, source_bytes)

    functions: list[FunctionRecord] = []
    classes: list[ClassRecord] = []

    for d in _find_definitions("Python", root, source_bytes):
        node = d.node
        parent_class = d.parent_class
        source_node = d.source_node
        decorators = [_node_text(n, source_bytes) for n in d.decorator_nodes]

        if d.kind == "function":
            name_node = node.child_by_field_name("name")
            func_name = _node_text(name_node, source_bytes) if name_node else "unknown"

            params_node = node.child_by_field_name("parameters")
            params = []
            if params_node:
                for p in params_node.children:
                    if p.type not in (",", "(", ")", "comment"):
                        params.append(_node_text(p, source_bytes))

            ret_node = node.child_by_field_name("return_type")
            ret_annotation = _node_text(ret_node, source_bytes) if ret_node else None

            docstring = _extract_python_docstring(node, source_bytes)
            source_code = _clean_indentation(_node_text(source_node, source_bytes))
            signature = _build_python_function_signature(node, source_bytes)
            used_imports = _filter_used_imports(file_imports, source_code)

            functions.append(FunctionRecord(
                repo=repo,
                file_path=file_path,
                language="Python",
                func_name=func_name,
                parameters=params,
                return_annotation=ret_annotation,
                docstring=docstring,
                source_code=source_code,
                signature=signature,
                used_imports=used_imports,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                start_byte=source_node.start_byte,
                end_byte=source_node.end_byte,
                is_method=parent_class is not None,
                parent_class=parent_class,
                decorators=decorators,
            ))

        else:
            class_name = _python_class_name(node, source_bytes)

            bases_node = node.child_by_field_name("superclasses")
            parent_classes = []
            if bases_node:
                for b in bases_node.children:
                    # `superclasses` is tree-sitter's argument_list node, which
                    # holds real base classes AND any keyword arguments (e.g.
                    # `class Foo(TypedDict, total=False)` or
                    # `class Foo(Base, metaclass=ABCMeta)`) as siblings.
                    # keyword_argument nodes are not base classes and must be
                    # excluded, or e.g. "total=False" ends up listed as a
                    # parent class name.
                    if b.type not in (",", "(", ")", "comment", "keyword_argument"):
                        parent_classes.append(_node_text(b, source_bytes))

            docstring = _extract_python_docstring(node, source_bytes)
            source_code = _clean_indentation(_node_text(source_node, source_bytes))
            skeleton = _build_python_skeleton(node, source_bytes)
            used_imports = _filter_used_imports(file_imports, source_code)

            method_names = []
            has_constructor = False
            for child in node.children:
                if child.type == "block":
                    for item in child.children:
                        inner_node = item
                        if item.type == "decorated_definition":
                            inner_node = next(
                                (c for c in item.children
                                 if c.type in ("function_definition", "async_function_definition")),
                                None,
                            )
                        if inner_node and inner_node.type in ("function_definition", "async_function_definition"):
                            mn = inner_node.child_by_field_name("name")
                            if mn:
                                mname = _node_text(mn, source_bytes)
                                method_names.append(mname)
                                if mname == "__init__":
                                    has_constructor = True

            # @dataclass (and variants like @dataclasses.dataclass, or with
            # arguments e.g. @dataclass(frozen=True)) synthesizes __init__ at
            # runtime even when no explicit constructor is written in the body.
            if not has_constructor:
                has_constructor = any("dataclass" in d.lower() for d in decorators)

            classes.append(ClassRecord(
                repo=repo,
                file_path=file_path,
                language="Python",
                class_name=class_name,
                parent_classes=parent_classes,
                docstring=docstring,
                source_code=source_code,
                skeleton=skeleton,
                used_imports=used_imports,
                method_names=method_names,
                method_count=len(method_names),
                has_constructor=has_constructor,
                decorators=decorators,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                start_byte=source_node.start_byte,
                end_byte=source_node.end_byte,
            ))

    return functions, classes


# ─── Java Extraction ─────────────────────────────────────────────────────────

def _clean_block_comment(raw: str) -> Optional[str]:
    """Strip /* */ or /** */ delimiters and leading ' * ' from each line."""
    inner = re.sub(r"^/\*+", "", raw.strip())
    inner = re.sub(r"\*+/$", "", inner).strip()
    cleaned = "\n".join(re.sub(r"^\s*\*\s?", "", l) for l in inner.splitlines()).strip()
    return cleaned or None

def _java_preceding_comment(node, source_bytes: bytes) -> Optional[str]:
    """
    Return the cleaned text of the block_comment immediately preceding node,
    or None if no such comment exists.  Java docstrings are /** ... */ siblings,
    not children of the declaration node.
    """
    parent = node.parent
    if not parent:
        return None
    siblings = list(parent.children)
    idx = next((i for i, c in enumerate(siblings) if c == node), -1)
    if idx > 0:
        prev = siblings[idx - 1]
        if prev.type == "block_comment":
            raw = _node_text(prev, source_bytes)
            return _clean_block_comment(raw)
    return None


def _java_method_signature(method_node, source_bytes: bytes) -> str:
    """
    Reconstruct Java method signature: everything up to (not including) the body block.
    Returns e.g. 'public int search(List<T> list, T target)'.
    Handles both method_declaration (body=block) and constructor_declaration (body=constructor_body).
    """
    parts = []
    for child in method_node.children:
        if child.type in ("block", "constructor_body"):
            break
        parts.append(_node_text(child, source_bytes))
    return " ".join(parts).strip()


def _build_java_skeleton(class_node, source_bytes: bytes) -> str:
    """
    Build class skeleton: class signature + method signatures + empty bodies.
    """
    lines = []

    # Class signature: everything up to the class_body opening brace
    class_sig_parts = []
    for child in class_node.children:
        if child.type == "class_body":
            break
        class_sig_parts.append(_node_text(child, source_bytes))
    lines.append(" ".join(class_sig_parts).strip() + " {")

    # Class docstring
    class_doc = _java_preceding_comment(class_node, source_bytes)
    if class_doc:
        lines.append(f'    /** {class_doc} */')

    # Methods and constructors
    for child in class_node.children:
        if child.type != "class_body":
            continue
        for item in child.children:
            if item.type in ("method_declaration", "constructor_declaration"):
                doc = _java_preceding_comment(item, source_bytes)
                if doc:
                    lines.append(f"    /** {doc} */")
                sig = _java_method_signature(item, source_bytes)
                lines.append(f"    {sig} {{ }}")
                lines.append("")

    lines.append("}")
    return "\n".join(lines)


def _collect_java_imports(root, source_bytes: bytes) -> list[tuple[str, list[str]]]:
    """
    Collect Java import declarations.
    Returns (statement_text, [names_introduced]) tuples.
    For 'import java.util.List' → name is 'List' (last segment).
    For static 'import static Collections.sort' → name is 'sort'.
    """
    results = []
    for node in root.children:
        if node.type != "import_declaration":
            continue
        stmt_text = _node_text(node, source_bytes)
        for child in node.children:
            if child.type == "scoped_identifier":
                full = _node_text(child, source_bytes)
                name = full.split(".")[-1]
                if name != "*":
                    results.append((stmt_text, [name]))
                else:
                    results.append((stmt_text, ["*"]))
                break
    return results


def _extract_java(source: str, file_path: str, repo: str) -> tuple[list[FunctionRecord], list[ClassRecord]]:
    parser, _ = _get_parser("Java")
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    file_imports = _collect_java_imports(root, source_bytes)
    functions: list[FunctionRecord] = []
    classes: list[ClassRecord] = []

    for d in _find_definitions("Java", root, source_bytes):
        node = d.node
        parent_class = d.parent_class

        if d.kind == "class":
            class_name = _java_class_name(node, source_bytes)

            # Superclass
            parent_classes = []
            for child in node.children:
                if child.type == "superclass":
                    for sc in child.children:
                        if sc.type in ("type_identifier", "generic_type"):
                            parent_classes.append(_node_text(sc, source_bytes))
                elif child.type == "super_interfaces":
                    for sc in child.children:
                        if sc.type == "type_list":
                            for t in sc.children:
                                if t.type in ("type_identifier", "generic_type"):
                                    parent_classes.append(_node_text(t, source_bytes))

            docstring = _java_preceding_comment(node, source_bytes)
            source_code = _clean_indentation(_node_text(node, source_bytes))
            skeleton = _build_java_skeleton(node, source_bytes)
            used_imports = _filter_used_imports(file_imports, source_code)

            # Annotations on the class
            class_annotations = []
            for child in node.children:
                if child.type == "modifiers":
                    for mod in child.children:
                        if mod.type in ("marker_annotation", "annotation"):
                            class_annotations.append(_node_text(mod, source_bytes))

            method_names = []
            has_constructor = False
            for child in node.children:
                if child.type == "class_body":
                    for item in child.children:
                        if item.type == "method_declaration":
                            mn = next((c for c in item.children if c.type == "identifier"), None)
                            if mn:
                                method_names.append(_node_text(mn, source_bytes))
                        elif item.type == "constructor_declaration":
                            has_constructor = True

            classes.append(ClassRecord(
                repo=repo,
                file_path=file_path,
                language="Java",
                class_name=class_name,
                parent_classes=parent_classes,
                docstring=docstring,
                source_code=source_code,
                skeleton=skeleton,
                used_imports=used_imports,
                method_names=method_names,
                method_count=len(method_names),
                has_constructor=has_constructor,
                decorators=class_annotations,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                start_byte=node.start_byte,
                end_byte=node.end_byte,
            ))

        else:
            name_node = next((c for c in node.children if c.type == "identifier"), None)
            func_name = _node_text(name_node, source_bytes) if name_node else "unknown"

            # Parameters
            params = []
            for child in node.children:
                if child.type == "formal_parameters":
                    for p in child.children:
                        if p.type == "formal_parameter":
                            param_id = next(
                                (c for c in reversed(p.children) if c.type == "identifier"), None
                            )
                            if param_id:
                                params.append(_node_text(param_id, source_bytes))

            # Return type: first type-like node before identifier
            ret_annotation = None
            for child in node.children:
                if child.type == "identifier":
                    break
                if child.type not in ("modifiers", "type_parameters"):
                    ret_annotation = _node_text(child, source_bytes)

            docstring = _java_preceding_comment(node, source_bytes)
            source_code = _clean_indentation(_node_text(node, source_bytes))

            # Annotations from modifiers node
            method_annotations = []
            for child in node.children:
                if child.type == "modifiers":
                    for mod in child.children:
                        if mod.type in ("marker_annotation", "annotation"):
                            method_annotations.append(_node_text(mod, source_bytes))

            # Signature: sig line + docstring + { }
            sig_line = _java_method_signature(node, source_bytes)
            sig_parts = [sig_line + " { }"]
            if docstring:
                sig_parts = [f"/** {docstring} */", sig_line + " { }"]
            signature = "\n".join(sig_parts)

            used_imports = _filter_used_imports(file_imports, source_code)

            functions.append(FunctionRecord(
                repo=repo,
                file_path=file_path,
                language="Java",
                func_name=func_name,
                parameters=params,
                return_annotation=ret_annotation,
                docstring=docstring,
                source_code=source_code,
                signature=signature,
                used_imports=used_imports,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                start_byte=node.start_byte,
                end_byte=node.end_byte,
                is_method=parent_class is not None,
                parent_class=parent_class,
                decorators=method_annotations,
            ))

    return functions, classes


# ─── JavaScript Extraction ────────────────────────────────────────────────────

def _js_preceding_comment(node, source_bytes: bytes) -> Optional[str]:
    """
    Return cleaned JSDoc comment immediately preceding node, or None.
    Handles both /** ... */ block comments and // line comments.
    """
    parent = node.parent
    if not parent:
        return None
    siblings = list(parent.children)
    idx = next((i for i, c in enumerate(siblings) if c == node), -1)
    if idx > 0:
        prev = siblings[idx - 1]
        if prev.type == "comment":
            raw = _node_text(prev, source_bytes).strip()
            if raw.startswith("/**"):
                return _clean_block_comment(raw)
            elif raw.startswith("//"):
                return raw.lstrip("/").strip() or None
    return None


def _js_method_signature(method_node, source_bytes: bytes) -> str:
    """
    Reconstruct JS method signature: everything up to (not including) the body block.
    """
    parts = []
    for child in method_node.children:
        if child.type == "statement_block":
            break
        parts.append(_node_text(child, source_bytes))
    return " ".join(parts).strip()


def _build_js_skeleton(class_node, source_bytes: bytes) -> str:
    """
    Build JS class skeleton: class signature + method signatures + empty bodies.
    """
    lines = []

    # Class signature
    sig_parts = []
    for child in class_node.children:
        if child.type == "class_body":
            break
        sig_parts.append(_node_text(child, source_bytes))
    lines.append(" ".join(sig_parts).strip() + " {")

    class_doc = _js_preceding_comment(class_node, source_bytes)
    if class_doc:
        lines.append(f"    /** {class_doc} */")

    for child in class_node.children:
        if child.type != "class_body":
            continue
        for item in child.children:
            if item.type == "method_definition":
                doc = _js_preceding_comment(item, source_bytes)
                if doc:
                    lines.append(f"    /** {doc} */")
                sig = _js_method_signature(item, source_bytes)
                lines.append(f"    {sig} {{ }}")
                lines.append("")

    lines.append("}")
    return "\n".join(lines)


def _js_require_bound_names(declarator, source_bytes: bytes) -> list[str]:
    """
    Given a variable_declarator whose value is a require(...) call, return
    the name(s) it binds:
      const os = require('os')                    -> ["os"]
      const { readFile, writeFile: wf } = require('fs')
                                                    -> ["readFile", "wf"]
    For a renamed destructure (`writeFile: wf`), the *alias* is what's
    actually usable in the rest of the code, not the original property name.
    """
    names = []
    target = next(
        (c for c in declarator.children if c.type in ("identifier", "object_pattern")),
        None,
    )
    if target is None:
        return names
    if target.type == "identifier":
        names.append(_node_text(target, source_bytes))
    elif target.type == "object_pattern":
        for sub in target.children:
            if sub.type == "shorthand_property_identifier_pattern":
                names.append(_node_text(sub, source_bytes))
            elif sub.type == "pair_pattern":
                alias = next((c for c in sub.children if c.type == "identifier"), None)
                if alias:
                    names.append(_node_text(alias, source_bytes))
    return names


def _collect_js_imports(root, source_bytes: bytes) -> list[tuple[str, list[str]]]:
    """
    Collect both ES6 import statements and CommonJS require() calls.
    ES6: default imports, named imports, namespace imports.
    CommonJS: `const x = require('y')` and destructured
    `const { a, b: c } = require('y')`, at the file's top level.
    """
    results = []
    for node in root.children:
        if node.type == "import_statement":
            stmt_text = _node_text(node, source_bytes)
            names = []
            for child in node.children:
                if child.type == "import_clause":
                    for sub in child.children:
                        if sub.type == "identifier":
                            # default import: import fs from '...'
                            names.append(_node_text(sub, source_bytes))
                        elif sub.type == "named_imports":
                            # named: import { A, B as C }
                            for spec in sub.children:
                                if spec.type == "import_specifier":
                                    # alias takes priority
                                    alias = spec.child_by_field_name("alias")
                                    name_node = spec.child_by_field_name("name")
                                    if alias:
                                        names.append(_node_text(alias, source_bytes))
                                    elif name_node:
                                        names.append(_node_text(name_node, source_bytes))
                        elif sub.type == "namespace_import":
                            # import * as path
                            for ns in sub.children:
                                if ns.type == "identifier":
                                    names.append(_node_text(ns, source_bytes))
            if names:
                results.append((stmt_text, names))

        elif node.type in ("lexical_declaration", "variable_declaration"):
            # CommonJS: const/let/var x = require('y'), or destructured.
            # Previously entirely unrecognized -- every require()-based
            # dependency was invisible to used_imports regardless of
            # whether it was actually used in the code.
            for declarator in node.children:
                if declarator.type != "variable_declarator":
                    continue
                value = declarator.child_by_field_name("value")
                if value is None or value.type != "call_expression":
                    continue
                callee = value.child_by_field_name("function")
                if callee is None or callee.type != "identifier":
                    continue
                if _node_text(callee, source_bytes) != "require":
                    continue
                names = _js_require_bound_names(declarator, source_bytes)
                if names:
                    stmt_text = _node_text(node, source_bytes)
                    results.append((stmt_text, names))

    return results


# A fragment (<>...</>) is a jsx_element in recent grammars, a jsx_fragment in older ones.
_JSX_NODE_TYPES = frozenset({"jsx_element", "jsx_self_closing_element", "jsx_fragment"})


def _jsx_offsets(root, source_bytes: bytes) -> list[int]:
    """Start offsets of the outermost JSX elements in a file, in ascending order."""
    # Every JSX element ends in a closing tag or "/>"; most files hold neither.
    if b"</" not in source_bytes and b"/>" not in source_bytes:
        return []
    offsets = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in _JSX_NODE_TYPES:
            offsets.append(node.start_byte)
        else:
            stack.extend(reversed(node.children))
    return offsets


def _extract_js(source: str, file_path: str, repo: str) -> tuple[list[FunctionRecord], list[ClassRecord]]:
    parser, _ = _get_parser("JavaScript")
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    file_imports = _collect_js_imports(root, source_bytes)
    jsx_offsets = _jsx_offsets(root, source_bytes)

    def _contains_jsx(node) -> bool:
        i = bisect_left(jsx_offsets, node.start_byte)
        return i < len(jsx_offsets) and jsx_offsets[i] < node.end_byte

    functions: list[FunctionRecord] = []
    classes: list[ClassRecord] = []

    def _append_js_function(node, func_name: str, parent_class: Optional[str], is_arrow: bool = False):
        params = []
        for child in node.children:
            if child.type == "formal_parameters":
                for p in child.children:
                    # object_pattern (`{a, b}`) and array_pattern (`[c, d]`)
                    # destructuring were previously silently dropped entirely
                    # rather than captured as raw text -- confirmed on a plain
                    # .js file (manualChunks(id, { getModuleInfo, ... })), so
                    # this is a general JS gap, not a TypeScript-only symptom.
                    if p.type in ("identifier", "assignment_pattern", "rest_pattern",
                                  "object_pattern", "array_pattern"):
                        params.append(_node_text(p, source_bytes))
            elif child.type == "identifier" and is_arrow:
                # single-param arrow: x => x * 2
                params.append(_node_text(child, source_bytes))

        docstring = _js_preceding_comment(node, source_bytes) if not is_arrow else None
        source_node = node

        if is_arrow:
            # For arrow functions, source_code should include the full assignment
            # Walk up to the lexical/variable declaration to get `const f = (x) => ...`
            decl = node.parent  # variable_declarator
            if decl and decl.type == "variable_declarator":
                lex = decl.parent  # lexical_declaration or variable_declaration
                if lex and lex.type in ("lexical_declaration", "variable_declaration"):
                    source_node = lex

            # Build signature — detect if arrow body is a block or expression
            arrow_text = _node_text(node, source_bytes)
            has_block_body = any(c.type == "statement_block" for c in node.children)

            if has_block_body:
                # Block body: const f = (x) => { ... } → signature ends with { }
                arrow_prefix = arrow_text.split("{")[0].rstrip()
                sig_line = f"{func_name} = {arrow_prefix} {{ }}"
            else:
                # Expression body: const f = (x) => x * 2 → keep as-is, no { }
                sig_line = f"{func_name} = {arrow_text}"

            sig_parts = [sig_line]
        else:
            sig_line = _js_method_signature(node, source_bytes)
            sig_parts = [sig_line + " { }"]

        if docstring:
            sig_parts = [f"/** {docstring} */"] + sig_parts
        signature = "\n".join(sig_parts)

        source_code = _clean_indentation(_node_text(source_node, source_bytes))
        used_imports = _filter_used_imports(file_imports, source_code)

        functions.append(FunctionRecord(
            repo=repo,
            file_path=file_path,
            language="JavaScript",
            func_name=func_name,
            parameters=params,
            return_annotation=None,  # JS has no return type annotations in vanilla JS
            docstring=docstring,
            source_code=source_code,
            signature=signature,
            used_imports=used_imports,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            start_byte=source_node.start_byte,
            end_byte=source_node.end_byte,
            is_method=parent_class is not None,
            parent_class=parent_class,
            decorators=[],
            contains_jsx=_contains_jsx(source_node),
        ))

    for d in _find_definitions("JavaScript", root, source_bytes):
        node = d.node

        if d.kind == "class":
            class_name = _js_class_name(node, source_bytes)

            parent_classes = []
            for child in node.children:
                if child.type == "class_heritage":
                    for sub in child.children:
                        if sub.type == "identifier":
                            parent_classes.append(_node_text(sub, source_bytes))

            docstring = _js_preceding_comment(node, source_bytes)
            source_code = _clean_indentation(_node_text(node, source_bytes))
            skeleton = _build_js_skeleton(node, source_bytes)
            used_imports = _filter_used_imports(file_imports, source_code)

            method_names = []
            has_constructor = False
            for child in node.children:
                if child.type == "class_body":
                    for item in child.children:
                        if item.type == "method_definition":
                            mn = next((c for c in item.children if c.type == "property_identifier"), None)
                            if mn:
                                mname = _node_text(mn, source_bytes)
                                method_names.append(mname)
                                if mname == "constructor":
                                    has_constructor = True

            classes.append(ClassRecord(
                repo=repo,
                file_path=file_path,
                language="JavaScript",
                class_name=class_name,
                parent_classes=parent_classes,
                docstring=docstring,
                source_code=source_code,
                skeleton=skeleton,
                used_imports=used_imports,
                method_names=method_names,
                method_count=len(method_names),
                has_constructor=has_constructor,
                decorators=[],
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                start_byte=node.start_byte,
                end_byte=node.end_byte,
                contains_jsx=_contains_jsx(node),
            ))

        elif node.type == "arrow_function":
            # const/let/var arrowFunc = (x) => x * 2 -- the walk found the arrow
            # as a child of its variable_declarator, which holds the name.
            name_node = next((c for c in node.parent.children if c.type == "identifier"), None)
            func_name = _node_text(name_node, source_bytes) if name_node else "unknown"
            _append_js_function(node, func_name, d.parent_class, is_arrow=True)

        else:
            # function_declaration names itself with an identifier, a
            # method_definition with a property_identifier.
            name_type = "identifier" if node.type == "function_declaration" else "property_identifier"
            name_node = next((c for c in node.children if c.type == name_type), None)
            func_name = _node_text(name_node, source_bytes) if name_node else "unknown"
            _append_js_function(node, func_name, d.parent_class)

    return functions, classes


# ─── C++ Extraction ──────────────────────────────────────────────────────────

def _cpp_preceding_comment(node, source_bytes: bytes) -> Optional[str]:
    """
    Return cleaned comment immediately preceding node, or None.
    Handles both /** ... */ block comments and // line comments.
    C++ uses the same sibling-comment convention as Java.
    """
    parent = node.parent
    if not parent:
        return None
    siblings = list(parent.children)
    idx = next((i for i, c in enumerate(siblings) if c == node), -1)
    if idx > 0:
        prev = siblings[idx - 1]
        if prev.type == "comment":
            raw = _node_text(prev, source_bytes).strip()
            if raw.startswith("/**") or raw.startswith("/*"):
                return _clean_block_comment(raw)
            elif raw.startswith("//"):
                return raw.lstrip("/").strip() or None
    return None


def _cpp_find_function_declarator(func_node) -> Optional[object]:
    """
    Find the function_declarator node inside a function_definition.
    Handles direct children and pointer/reference-wrapped declarators:
      - void foo()            → function_declarator is direct child
      - Node* foo()           → pointer_declarator → function_declarator
      - const T& foo()        → reference_declarator → function_declarator
      - T** foo()             → pointer_declarator → pointer_declarator → function_declarator
    """
    def _search(node, depth=0) -> Optional[object]:
        if depth > 5:
            return None
        if node.type == "function_declarator":
            return node
        if node.type in ("pointer_declarator", "reference_declarator",
                         "abstract_pointer_declarator"):
            for child in node.children:
                result = _search(child, depth + 1)
                if result:
                    return result
        return None

    for child in func_node.children:
        result = _search(child)
        if result:
            return result
        # Conversion operators (`operator int() const { ... }`) are not
        # wrapped in a function_declarator at all -- tree-sitter-cpp gives
        # them their own operator_cast node as a direct sibling, containing
        # the target type plus an abstract_function_declarator for the
        # (always-empty) parameter list. Return the operator_cast node
        # itself; callers that need it check for this type specifically.
        if child.type == "operator_cast":
            return child
    return None


def _cpp_qualifier_from_declarator(decl_node, source_bytes: bytes) -> Optional[str]:
    """
    For an out-of-class qualified definition (e.g. `ResourceLoader::load`),
    return the immediately-enclosing scope name ("ResourceLoader"). For a
    nested qualifier (`Log::LogMessage::valid`), tree-sitter nests
    qualified_identifier so the innermost one holds the immediate scope
    ("LogMessage") alongside the final identifier -- that innermost
    namespace_identifier is what we want, not the outermost one.
    Returns None if the declarator isn't qualified at all (an in-class,
    unqualified definition, or a free function).
    """
    for sub in decl_node.children:
        if sub.type == "qualified_identifier":
            # Descend to the innermost qualified_identifier.
            node = sub
            while True:
                inner = next((c for c in node.children if c.type == "qualified_identifier"), None)
                if inner is None:
                    break
                node = inner
            scope = next((c for c in node.children if c.type == "namespace_identifier"), None)
            return _node_text(scope, source_bytes) if scope else None
    return None


def _cpp_extract_name_from_declarator(decl_node, source_bytes: bytes) -> str:
    """
    Extract function name from a function_declarator node.
    Handles: identifier, field_identifier, qualified_identifier, destructor_name,
    operator_name (operator overloads, e.g. `operator[]`), and operator_cast
    (conversion operators, e.g. `operator int()` -> "operator int").
    """
    if decl_node.type == "operator_cast":
        # Text-based rather than node-filtering: robust regardless of how
        # deeply the parameter list ends up nested for pointer/reference
        # conversion targets (`operator T*()`, `operator T&()`), since tree-
        # sitter wraps those in an extra abstract_pointer_declarator /
        # abstract_reference_declarator layer around abstract_function_declarator
        # that a flat children-type filter would otherwise miss.
        full_text = _node_text(decl_node, source_bytes)
        before_parens = full_text.split("(", 1)[0].strip()
        return before_parens if before_parens else "operator"

    for sub in decl_node.children:
        if sub.type in ("identifier", "field_identifier"):
            return _node_text(sub, source_bytes)
        elif sub.type == "operator_name":
            return _node_text(sub, source_bytes)
        elif sub.type == "qualified_identifier":
            # Walk to deepest name-bearing node — e.g. Log::LogMessage::valid
            # -> 'valid', or LawnApp::~LawnApp -> '~LawnApp' (a qualified,
            # out-of-class destructor definition: destructor_name and
            # operator_name are also valid terminal nodes here, not just
            # plain identifier/field_identifier -- previously missing this
            # meant any qualified destructor or qualified operator overload
            # fell through to "unknown" even though is_method/parent_class
            # were already being derived correctly from the same qualifier.
            def _last_id(n) -> Optional[str]:
                for c in reversed(n.children):
                    if c.type in ("identifier", "field_identifier"):
                        return _node_text(c, source_bytes)
                    elif c.type in ("destructor_name", "operator_name"):
                        return _node_text(c, source_bytes)
                    elif c.type == "qualified_identifier":
                        r = _last_id(c)
                        if r:
                            return r
                return None
            name = _last_id(sub)
            if name:
                return name
        elif sub.type == "destructor_name":
            return _node_text(sub, source_bytes)
    return "unknown"


def _cpp_function_name(func_node, source_bytes: bytes) -> str:
    """
    Extract function name from a function_definition node.
    Handles plain identifiers, field_identifiers, qualified names (Foo::bar),
    pointer return types (Node* foo()), and reference return types (T& foo()).
    """
    decl = _cpp_find_function_declarator(func_node)
    if decl:
        return _cpp_extract_name_from_declarator(decl, source_bytes)
    return "unknown"


def _cpp_function_params(func_node, source_bytes: bytes) -> list[str]:
    """Extract parameter names from a function_definition node."""
    params = []
    decl = _cpp_find_function_declarator(func_node)
    if not decl:
        return params
    # Conversion operators nest their (always-empty, by C++ rules)
    # parameter_list inside abstract_function_declarator, which for a
    # pointer/reference conversion target (`operator T*()`) is itself
    # wrapped another level deep in abstract_pointer_declarator /
    # abstract_reference_declarator -- search recursively rather than only
    # checking direct children, the same way _cpp_find_function_declarator
    # already does for the analogous pointer/reference return-type case.
    def _find_parameter_list(node, depth=0):
        if depth > 5:
            return None
        for c in node.children:
            if c.type == "parameter_list":
                return c
            if c.type in ("abstract_function_declarator", "abstract_pointer_declarator",
                          "abstract_reference_declarator"):
                found = _find_parameter_list(c, depth + 1)
                if found is not None:
                    return found
        return None

    plist = _find_parameter_list(decl) if decl.type == "operator_cast" else next(
        (c for c in decl.children if c.type == "parameter_list"), None
    )
    if plist is not None:
        for p in plist.children:
            if p.type == "parameter_declaration":
                # Last identifier in the declaration is the param name
                param_id = next(
                    (c for c in reversed(p.children)
                     if c.type in ("identifier", "reference_declarator",
                                   "pointer_declarator")),
                    None,
                )
                if param_id:
                    params.append(_node_text(param_id, source_bytes))
    return params


def _cpp_return_type(func_node, source_bytes: bytes) -> Optional[str]:
    """
    Extract return type from a function_definition node.
    Everything before the function_declarator (or pointer_declarator wrapping it).
    """
    parts = []
    for child in func_node.children:
        # Stop at the declarator chain — pointer_declarator wraps function_declarator
        if child.type in ("function_declarator", "pointer_declarator",
                          "reference_declarator", "operator_cast"):
            break
        if child.type not in ("storage_class_specifier", "type_qualifier",
                               "virtual", "explicit", "inline", "static"):
            text = _node_text(child, source_bytes).strip()
            if text:
                parts.append(text)
    return " ".join(parts) if parts else None


def _cpp_method_signature(func_node, source_bytes: bytes) -> str:
    """
    Reconstruct C++ method signature: everything up to (not including) the body.
    Returns e.g. 'void push(int val)'.
    """
    parts = []
    for child in func_node.children:
        if child.type == "compound_statement":
            break
        parts.append(_node_text(child, source_bytes))
    return " ".join(parts).strip()


def _build_cpp_skeleton(class_node, source_bytes: bytes) -> str:
    """
    Build C++ class skeleton: class signature + method signatures + empty bodies.
    """
    lines = []

    # Class signature: everything up to field_declaration_list
    sig_parts = []
    for child in class_node.children:
        if child.type == "field_declaration_list":
            break
        sig_parts.append(_node_text(child, source_bytes))
    lines.append(" ".join(sig_parts).strip() + " {")

    # Class docstring
    class_doc = _cpp_preceding_comment(class_node, source_bytes)
    if class_doc:
        lines.append(f"    /** {class_doc} */")

    # Methods inside field_declaration_list
    for child in class_node.children:
        if child.type != "field_declaration_list":
            continue
        for item in child.children:
            if item.type == "function_definition":
                doc = _cpp_preceding_comment(item, source_bytes)
                if doc:
                    lines.append(f"    /** {doc} */")
                sig = _cpp_method_signature(item, source_bytes)
                lines.append(f"    {sig} {{ }}")
                lines.append("")
            elif item.type == "access_specifier":
                # Preserve public:/private:/protected: labels
                lines.append(_node_text(item, source_bytes) + ":")

    lines.append("};")
    return "\n".join(lines)


def _collect_cpp_includes(root, source_bytes: bytes) -> list[tuple[str, list[str]]]:
    """
    Collect C++ #include directives.
    Returns (statement_text, [header_stem]) tuples.
    e.g. #include <vector> → ("...", ["vector"])
         #include "mylib.h" → ("...", ["mylib"])
    """
    results = []
    for node in root.children:
        if node.type != "preproc_include":
            continue
        stmt_text = _node_text(node, source_bytes)
        for child in node.children:
            if child.type in ("system_lib_string", "string_literal"):
                raw = _node_text(child, source_bytes).strip('<>"')
                # e.g. "vector", "mylib.h" → stem without extension
                stem = Path(raw).stem
                if stem:
                    results.append((stmt_text, [stem]))
                break
    return results


def _extract_cpp(source: str, file_path: str, repo: str) -> tuple[list[FunctionRecord], list[ClassRecord]]:
    parser, _ = _get_parser("C++")
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    root = tree.root_node

    file_includes = _collect_cpp_includes(root, source_bytes)
    functions: list[FunctionRecord] = []
    classes: list[ClassRecord] = []

    for d in _find_definitions("C++", root, source_bytes):
        node = d.node
        parent_class = d.parent_class

        if d.kind == "class":
            class_name = _cpp_class_name(node, source_bytes)
            # Base classes
            parent_classes = []
            for child in node.children:
                if child.type == "base_class_clause":
                    for sub in child.children:
                        if sub.type == "type_identifier":
                            parent_classes.append(_node_text(sub, source_bytes))

            docstring = _cpp_preceding_comment(node, source_bytes)
            source_code = _clean_indentation(_node_text(node, source_bytes))
            skeleton = _build_cpp_skeleton(node, source_bytes)
            used_imports = _filter_used_imports(file_includes, source_code)

            # Methods
            method_names = []
            has_constructor = False
            for child in node.children:
                if child.type == "field_declaration_list":
                    for item in child.children:
                        # Templated methods (`template<class T> operator T*() ...`)
                        # are wrapped in template_declaration; unwrap it the
                        # same way the top-level walk already does for
                        # top-level templated functions/classes, or these
                        # methods are entirely invisible here.
                        method_item = item
                        if item.type == "template_declaration":
                            method_item = next(
                                (c for c in item.children if c.type == "function_definition"),
                                None,
                            )
                        if method_item is not None and method_item.type == "function_definition":
                            mname = _cpp_function_name(method_item, source_bytes)
                            method_names.append(mname)
                            # Guard against both class_name and mname
                            # independently falling back to the "unknown"
                            # sentinel and spuriously "matching" each other.
                            if mname == class_name and mname != "unknown":
                                has_constructor = True

            classes.append(ClassRecord(
                repo=repo,
                file_path=file_path,
                language="C++",
                class_name=class_name,
                parent_classes=parent_classes,
                docstring=docstring,
                source_code=source_code,
                skeleton=skeleton,
                used_imports=used_imports,
                method_names=method_names,
                method_count=len(method_names),
                has_constructor=has_constructor,
                decorators=[],
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                start_byte=node.start_byte,
                end_byte=node.end_byte,
            ))

        else:
            func_name = _cpp_function_name(node, source_bytes)

            # An out-of-class definition (`ResourceLoader::load(...) { ... }`)
            # is a real method even though tree-recursion never descended
            # into a class body to reach it -- the qualifier itself is
            # authoritative evidence of that, and func_name already strips
            # it when deriving the name, so use the same information here.
            decl = _cpp_find_function_declarator(node)
            qualifier = _cpp_qualifier_from_declarator(decl, source_bytes) if decl else None
            effective_parent_class = parent_class if parent_class is not None else qualifier
            effective_is_method = effective_parent_class is not None

            params = _cpp_function_params(node, source_bytes)
            ret_annotation = _cpp_return_type(node, source_bytes)
            docstring = _cpp_preceding_comment(node, source_bytes)
            source_code = _clean_indentation(_node_text(node, source_bytes))

            sig_line = _cpp_method_signature(node, source_bytes)
            sig_parts = [sig_line + " { }"]
            if docstring:
                sig_parts = [f"/** {docstring} */", sig_line + " { }"]
            signature = "\n".join(sig_parts)

            used_imports = _filter_used_imports(file_includes, source_code)

            functions.append(FunctionRecord(
                repo=repo,
                file_path=file_path,
                language="C++",
                func_name=func_name,
                parameters=params,
                return_annotation=ret_annotation,
                docstring=docstring,
                source_code=source_code,
                signature=signature,
                used_imports=used_imports,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                start_byte=node.start_byte,
                end_byte=node.end_byte,
                is_method=effective_is_method,
                parent_class=effective_parent_class,
                decorators=[],
            ))

    return functions, classes


# ─── Public API ──────────────────────────────────────────────────────────────

LANGUAGE_EXTENSIONS = {
    "Python": {".py"},
    "Java": {".java"},
    # .ts/.tsx deliberately excluded: SIEVE only ships a JavaScript grammar
    # (tree-sitter-javascript), which has no real TypeScript support. Parsing
    # .ts/.tsx with it silently corrupts typed parameters (e.g. "store: Store"
    # is misparsed and the type name gets stored as if it were the parameter
    # name) rather than failing loudly. TypeScript is out of scope; only
    # ingest files SIEVE can actually parse correctly.
    "JavaScript": {".js", ".jsx"},
    "C++": {".cpp", ".cc", ".cxx", ".h", ".hpp", ".hxx"},
}


# Directories never entered during extraction: vendored third-party code, build
# output and virtualenvs. Matched by exact, case-sensitive directory name on the
# path relative to the repo root, at any depth. The walk prunes them, so their
# contents are never listed.
#
# "external" and "env" are deliberately NOT here: both are ordinary names for
# real source (a Java package called `env`, a project's own `external` module),
# and skipping them would silently drop genuine code. Hidden directories are
# not skipped as a class either; only the dot-names listed here are.
EXTRACTION_SKIP_DIRS = frozenset({
    "vendor", "vendored", "third_party", "third-party", "site-packages",
    "node_modules", "dist", "build", "venv", ".venv", ".tox", ".eggs",
})

# Test directories, matched the same way (relative path, any depth).
TEST_DIR_NAMES = frozenset({"test", "tests", "__tests__", "spec", "specs"})

# Test file name rules, judged on the file name only (never on its directories).
# This is the single source of truth: Pass 1 (count_repo_contents) and Pass 2
# (extract_from_repo) both select files through _iter_source_files, which calls
# is_test_file, so the two cannot disagree about which files are eligible.
#
# The rules apply to every language; they are deliberately not scoped per
# language, because that is what extraction has always done (a Python file
# called TestApp.py or a C++ file called TestX.cpp has always been dropped).
# ".test.ts" / ".spec.ts" cannot match an eligible file today (TypeScript is
# not in LANGUAGE_EXTENSIONS) and are kept so the rule list stays complete.
_TEST_FILE_PREFIXES = ("test_", "Test")
_TEST_FILE_SUFFIXES = (
    "_test.py",
    "Test.java",
    ".test.js", ".spec.js", ".test.jsx", ".spec.jsx",
    ".test.ts", ".spec.ts",
    "_test.cpp", "_test.cc",
)


def is_test_file(path) -> bool:
    """
    True if the file name marks a test file that must be left out of the corpus.

    Only the final path component is judged, case-sensitively. Test
    *directories* are handled separately, by pruning in _iter_source_files.
    """
    name = os.path.basename(os.fspath(path))
    return name.startswith(_TEST_FILE_PREFIXES) or name.endswith(_TEST_FILE_SUFFIXES)


def _is_vendored_or_minified_js_name(relative_path: str) -> bool:
    """JavaScript files dropped on their path alone: *.min.js, *.bundle.js, or anything with node_modules in the path."""
    fp = relative_path.lower()
    return fp.endswith((".min.js", ".bundle.js")) or "node_modules" in fp


def _looks_minified_js(source: str) -> bool:
    """JavaScript dropped on its content: a line over 1000 characters, or an average line over 300."""
    lines = source.splitlines()
    if not lines:
        return False
    max_line = max(len(l) for l in lines)
    avg_line = sum(len(l) for l in lines) / len(lines)
    return max_line > 1000 or avg_line > 300


# Code that bundlers write into their output and that hand-written files do not
# contain. A bundle that was not minified has ordinary line lengths, so
# _looks_minified_js misses it. The patterns match the generated code itself,
# not a mention of its name, so a webpack config that refers to
# __webpack_require__ is kept. Rollup writes no such code, so an unminified
# Rollup bundle cannot be recognised this way.
_JS_BUNDLE_MARKERS = re.compile(
    r"""
    # webpack, entry file (after "return" in its UMD form)
      ^(?:return[ ])?/\*{6}/[^\n]*//[ ]webpackBootstrap
    | ^[ \t/*]*function[ ]__webpack_require__\(
    # webpack 1-3, chunk
    | ^webpackJsonp\w*\(\[
    # webpack 4 and later, chunk for browsers, then for Node
    | ^\([^\n]{0,40}\[["']webpack(?:Jsonp|Chunk)[^\n]*\.push\(\[
    | ^exports\.ids[ ]=[ ]\[[^\n]*\];\nexports\.modules[ ]=[ ]\{
    # Browserify
    | function[ ]\w\(\w,\w\)\{if\(!\w\[\w\]\)\{if\(!\w\[\w\]\)
    # Parcel
    | ^//[ ]modules[ ]are[ ]defined[ ]as[ ]an[ ]array\n//[ ]\[[ ]module[ ]function,
    # esbuild and Rolldown, when they wrap a CommonJS module
    | ^[ \t]*var[ ]__commonJS\w*[ ]=[ ]\(
    """,
    re.MULTILINE | re.VERBOSE,
)


def _looks_bundled_js(source: str) -> bool:
    """JavaScript dropped on its content: it carries the module loader or chunk wrapper of a bundler."""
    return _JS_BUNDLE_MARKERS.search(source) is not None


def _is_generated_js(source: str) -> bool:
    """The content rule for JavaScript, shared by both passes: minified or bundled."""
    return _looks_minified_js(source) or _looks_bundled_js(source)


def _count_files_with_extensions(top: str, extensions: set[str]) -> int:
    """Count files below top whose suffix is in extensions (listing only; nothing is read)."""
    total = 0
    for _, _, filenames in os.walk(top):
        total += sum(1 for name in filenames if os.path.splitext(name)[1] in extensions)
    return total


def _iter_source_files(
    root: Path,
    extensions: set[str],
    skipped: Optional[list[int]] = None,
    language: Optional[str] = None,
) -> Iterator[Path]:
    """
    Yield the eligible source files below root, in a deterministic order: the
    files of a directory (sorted by name) first, then its subdirectories
    (sorted by name), depth first.

    Directories in EXTRACTION_SKIP_DIRS and TEST_DIR_NAMES are pruned in place,
    judged on names *below* root only, so the directories above root (for
    example a clone stored under a folder called "tests") never matter. The
    walk never lists a pruned directory.

    Files are eligible when their extension is in extensions, they are not
    test files (is_test_file) and, for language "JavaScript", they are not
    vendored or minified by name (_is_vendored_or_minified_js_name). Content
    based rules (minified and bundled JS) need the file text and are applied by
    the callers through _is_generated_js.

    If skipped is given (a one-element list), the number of files with a
    matching extension inside EXTRACTION_SKIP_DIRS subtrees is added to
    skipped[0]. That is the only case in which a skipped tree is listed, and
    it is for counting, not extraction. Files inside test directories are not
    counted: they are not skipped because of the skip list.

    Both count_repo_contents and extract_from_repo go through here so their
    directory handling cannot drift apart.
    """
    for dirpath, dirnames, filenames in os.walk(root):
        kept = []
        for name in sorted(dirnames):
            if name in TEST_DIR_NAMES:
                continue
            if name in EXTRACTION_SKIP_DIRS:
                if skipped is not None:
                    full = os.path.join(dirpath, name)
                    if not os.path.islink(full):
                        skipped[0] += _count_files_with_extensions(full, extensions)
                continue
            kept.append(name)
        dirnames[:] = kept

        for name in sorted(filenames):
            if os.path.splitext(name)[1] not in extensions:
                continue
            if is_test_file(name):
                continue
            file_path = Path(dirpath) / name
            if language == "JavaScript" and _is_vendored_or_minified_js_name(
                    str(file_path.relative_to(root))):
                continue
            if file_path.is_file():
                yield file_path


def count_skipped_files(repo_path: str, language: str) -> int:
    """
    How many source files of this language sit inside EXTRACTION_SKIP_DIRS
    subtrees of the repo, i.e. were passed over by extraction because of the
    skip list. Used for the manifest. Lists the skipped trees (never reads the
    files), which extraction itself does not.
    """
    skipped = [0]
    for _ in _iter_source_files(Path(repo_path), LANGUAGE_EXTENSIONS.get(language, set()), skipped):
        pass
    return skipped[0]


def count_minified_files(repo_path: str, language: str) -> int:
    """
    How many JavaScript files extraction passed over as minified or bundled, by
    name or by content; 0 for every other language. Used for the manifest.
    Files inside skipped or test directories and test files are not counted:
    they are left out for that reason first.
    """
    if language != "JavaScript":
        return 0
    root = Path(repo_path)
    total = 0
    # Without language, the walk also yields the files dropped by name.
    for file_path in _iter_source_files(root, LANGUAGE_EXTENSIONS[language]):
        if _is_vendored_or_minified_js_name(str(file_path.relative_to(root))):
            total += 1
            continue
        try:
            source = _decode_source(file_path.read_bytes())
        except OSError:
            continue
        if _is_generated_js(source):
            total += 1
    return total


def extract_from_file(
    file_path: str,
    language: str,
    repo: str,
    relative_path: str = None,
    include_ast: bool = False,
) -> tuple[list[FunctionRecord], list[ClassRecord]]:
    """
    Extract function and class records from a single source file.

    Args:
        file_path:    Absolute path to the file (used for reading)
        language:     Target language
        repo:         Repo name (e.g. "owner/repo")
        relative_path: Path relative to repo root stored in records.
                       Falls back to file_path if not provided.
        include_ast:  If True, populate ast_depth, ast_num_nodes,
                      ast_node_types, and full ast JSON on every record.
                      If False, only ast_depth, ast_num_nodes, ast_node_types
                      are populated (full ast stays None).

    Returns:
        (functions, classes) — lists of records extracted from this file
    """
    stored_path = relative_path if relative_path is not None else file_path
    try:
        raw = Path(file_path).read_bytes()
        source = _decode_source(raw)
    except Exception as e:
        logger.warning(f"Could not read {file_path}: {e}")
        return [], []

    # ── Minified and bundled files (JS only) ──────────────────────────────────
    if language == "JavaScript":
        if _is_vendored_or_minified_js_name(stored_path):
            logger.debug(f"Skipping minified/vendor JS: {stored_path}")
            return [], []
        if _is_generated_js(source):
            logger.debug(f"Skipping minified/bundled JS: {stored_path}")
            return [], []

    try:
        if language == "Python":
            functions, classes = _extract_python(source, stored_path, repo)
        elif language == "Java":
            functions, classes = _extract_java(source, stored_path, repo)
        elif language == "JavaScript":
            functions, classes = _extract_js(source, stored_path, repo)
        elif language == "C++":
            functions, classes = _extract_cpp(source, stored_path, repo)
        else:
            logger.warning(f"Extraction for {language} not yet implemented.")
            return [], []
    except RecursionError:
        logger.warning(f"Recursion limit hit parsing {file_path} — skipping file")
        return [], []
    except Exception as e:
        logger.warning(f"Extraction failed for {file_path}: {e} — skipping file")
        return [], []

    # ── Byte offsets: from the parsed text to the file on disk ────────────────
    offsets = _FileOffsets(raw, source)
    for record in functions + classes:
        record.start_byte = offsets.in_file(record.start_byte)
        record.end_byte   = offsets.in_file(record.end_byte)

    # ── AST feature annotation ────────────────────────────────────────────────
    for record in functions + classes:
        depth, num_nodes, node_types, ast_json = _compute_ast_features(
            record.source_code, language, include_full_ast=include_ast
        )
        record.ast_depth      = depth
        record.ast_num_nodes  = num_nodes
        record.ast_node_types = node_types
        record.ast            = ast_json

        from sieve.core.metrics import compute_metrics
        m = compute_metrics(record.source_code, language)
        record.loc                   = m.get("loc")
        record.sloc                  = m.get("sloc")
        record.lloc                  = m.get("lloc")
        record.comments              = m.get("comments")
        record.multi                 = m.get("multi")
        record.blank                 = m.get("blank")
        record.comment_ratio         = m.get("comment_ratio")
        record.cyclomatic_complexity = m.get("cyclomatic_complexity")
        record.max_nesting_depth     = m.get("max_nesting_depth")
        record.h1                    = m.get("h1")
        record.h2                    = m.get("h2")
        record.N1                    = m.get("N1")
        record.N2                    = m.get("N2")
        record.vocabulary            = m.get("vocabulary")
        record.halstead_length       = m.get("halstead_length")
        record.calculated_length     = m.get("calculated_length")
        record.volume                = m.get("volume")
        record.difficulty            = m.get("difficulty")
        record.effort                = m.get("effort")
        record.time                  = m.get("time")
        record.bugs                  = m.get("bugs")
        record.maintainability_index = m.get("maintainability_index")

    return functions, classes


def count_repo_contents(
    repo_path: str,
    language: str,
    granularities: list[str],
) -> tuple[int, int]:
    """
    Pass 1: count the functions and classes that extract_from_repo would
    extract from a repo, without extracting them.

    The count is exact, not an estimate. Pass 1 and Pass 2 select the same
    files (both go through _iter_source_files and apply the same JS content
    rule) and find the same definitions in each file (both consume
    _find_definitions, the one parse-only walk per language), so with no caps
    the two return the same numbers. Nothing else is done here: no records are
    built, no metrics or AST features are computed and no imports are
    collected.

    The one thing Pass 1 cannot see is a file Pass 2 gives up on while building
    its records (an unexpected error in record building); the walk itself fails
    identically in both.

    Returns:
        (num_functions, num_classes); a count for a granularity that is not
        requested is 0.
    """
    extensions = LANGUAGE_EXTENSIONS.get(language, set())
    num_functions = 0
    num_classes   = 0

    root = Path(repo_path)

    # File eligibility (skip dirs, test dirs, test file names, vendored JS
    # names) is decided once, in _iter_source_files, which extract_from_repo
    # uses as well.
    for file_path in _iter_source_files(root, extensions, language=language):
        try:
            source = _decode_source(file_path.read_bytes())

            # Skip minified and bundled JS (same content rule as extract_from_file)
            if language == "JavaScript" and _is_generated_js(source):
                continue

            definitions = _parse_definitions(source, language)
        except Exception:
            continue

        fc = sum(1 for d in definitions if d.kind == "function")
        if "function" in granularities:
            num_functions += fc
        if "class" in granularities:
            num_classes += len(definitions) - fc

    return num_functions, num_classes


def extract_from_repo(
    repo_path: str,
    language: str,
    repo_name: str,
    granularities: list[str],
    include_ast: bool = False,
    func_cap: Optional[int] = None,
    class_cap: Optional[int] = None,
) -> tuple[list[FunctionRecord], list[ClassRecord]]:
    """
    Walk a cloned repo and extract all matching source files.

    Args:
        repo_path:    Absolute path to cloned repo
        language:     Target language
        repo_name:    Full repo name (e.g. "owner/repo")
        granularities: List of granularity strings from config
        include_ast:  If True, populate full AST JSON on every record
        func_cap:     Stop extracting functions after this many (None = no cap)
        class_cap:    Stop extracting classes after this many (None = no cap)

    Returns:
        (all_functions, all_classes) across the entire repo
    """
    extensions = LANGUAGE_EXTENSIONS.get(language, set())
    all_functions: list[FunctionRecord] = []
    all_classes: list[ClassRecord] = []

    root = Path(repo_path)

    # File eligibility (skip dirs, test dirs, test file names, vendored JS
    # names) is decided once, in _iter_source_files, which count_repo_contents
    # uses as well.
    for file_path in _iter_source_files(root, extensions, language=language):
        # Early stop if both caps reached
        if (func_cap is not None and len(all_functions) >= func_cap and
                class_cap is not None and len(all_classes) >= class_cap):
            break

        funcs, classes = extract_from_file(
            str(file_path),
            language,
            repo_name,
            relative_path=str(file_path.relative_to(root)),
            include_ast=include_ast,
        )

        if "function" in granularities:
            if func_cap is not None:
                remaining = func_cap - len(all_functions)
                all_functions.extend(funcs[:remaining])
            else:
                all_functions.extend(funcs)

        if "class" in granularities:
            if class_cap is not None:
                remaining = class_cap - len(all_classes)
                all_classes.extend(classes[:remaining])
            else:
                all_classes.extend(classes)

        logger.debug(f"  {file_path.name}: {len(funcs)} functions, {len(classes)} classes")

    return all_functions, all_classes