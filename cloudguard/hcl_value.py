"""Tiny parser for HCL *values* (strings, lists, objects, jsonencode(...)).

Only what is needed to read IAM policies out of real Terraform files.  Anything
that cannot be evaluated statically (variables, resource references, function
calls) becomes the opaque string ``REF``; anything it cannot parse raises
``HclError`` so the caller can count the source as *unparsed* instead of guessing.
"""
from __future__ import annotations

import re

REF = "REF"


class HclError(ValueError):
    pass


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")
_NUMBER = re.compile(r"-?\d+(\.\d+)?")


class _Parser:
    def __init__(self, text: str):
        self.s, self.i = text, 0

    # -- low level -----------------------------------------------------------
    def ws(self, newlines: bool = True) -> None:
        s = self.s
        while self.i < len(s):
            c = s[self.i]
            if c in " \t\r" or (newlines and c == "\n"):
                self.i += 1
            elif c == "#" or s.startswith("//", self.i):
                j = s.find("\n", self.i)
                self.i = len(s) if j < 0 else j
            elif s.startswith("/*", self.i):
                j = s.find("*/", self.i + 2)
                self.i = len(s) if j < 0 else j + 2
            else:
                break

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def expect(self, ch: str) -> None:
        self.ws()
        if self.peek() != ch:
            raise HclError(f"expected {ch!r} at {self.i}")
        self.i += 1

    # -- values --------------------------------------------------------------
    def value(self):
        self.ws()
        c = self.peek()
        if c == '"':
            v = self.string()
        elif c == "[":
            v = self.list_()
        elif c == "{":
            v = self.object_()
        elif self.s.startswith("<<", self.i):
            v = self.heredoc()
        elif c.isdigit() or (c == "-" and self.s[self.i + 1:self.i + 2].isdigit()):
            m = _NUMBER.match(self.s, self.i)
            self.i = m.end()
            v = float(m.group()) if "." in m.group() else int(m.group())
        elif c.isalpha() or c == "_":
            v = self.identifier()
        else:
            raise HclError(f"unexpected {c!r} at {self.i}")
        return self.trailing_operators(v)

    def trailing_operators(self, v):
        """``a ? b : c``, ``a + b`` ... cannot be evaluated: skip to the end of the expression."""
        self.ws(newlines=False)
        if self.peek() in ("?", "+", "*", "/", "%", "=", "!", "<", ">", "&", "|") and \
                not self.s.startswith("=>", self.i):
            depth = 0
            while self.i < len(self.s):
                c = self.s[self.i]
                if c in "([{":
                    depth += 1
                elif c in ")]}":
                    if depth == 0:
                        break
                    depth -= 1
                elif c == "\n" and depth == 0:
                    break
                elif c == "," and depth == 0:
                    break
                elif c == '"':
                    self.string()
                    continue
                self.i += 1
            return REF
        return v

    def string(self) -> str:
        assert self.peek() == '"'
        self.i += 1
        out, s = [], self.s
        while self.i < len(s):
            c = s[self.i]
            if c == "\\":
                nxt = s[self.i + 1:self.i + 2]
                out.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(nxt, nxt))
                self.i += 2
            elif c == '"':
                self.i += 1
                return "".join(out)
            elif s.startswith("${", self.i) or s.startswith("%{", self.i):
                self.i = self._skip_braces(self.i + 1)
                out.append(REF)
            else:
                out.append(c)
                self.i += 1
        raise HclError("unterminated string")

    def _skip_braces(self, i: int) -> int:
        """``i`` points at '{'; return the index after the matching '}'."""
        depth, s = 0, self.s
        while i < len(s):
            if s[i] == '"':
                self.i = i
                self.string()
                i = self.i
                continue
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        raise HclError("unterminated interpolation")

    def heredoc(self) -> str:
        m = re.compile(r"<<-?\s*([A-Za-z_][A-Za-z0-9_]*)[ \t]*\n").match(self.s, self.i)
        if not m:
            raise HclError("bad heredoc")
        end = re.compile(rf"\n[ \t]*{re.escape(m.group(1))}\b").search(self.s, m.end() - 1)
        if not end:
            raise HclError("unterminated heredoc")
        body = self.s[m.end():end.start()]
        self.i = end.end()
        return re.sub(r"\$\{[^}]*\}", REF, body)

    def list_(self) -> list:
        self.expect("[")
        out = []
        while True:
            self.ws()
            if self.peek() == "]":
                self.i += 1
                return out
            if self.s.startswith("for ", self.i):
                raise HclError("for expression")
            out.append(self.value())
            self.ws()
            if self.peek() == ",":
                self.i += 1
            elif self.peek() != "]":
                raise HclError(f"bad list at {self.i}")

    def object_(self) -> dict:
        self.expect("{")
        out = {}
        while True:
            self.ws()
            if self.peek() == "}":
                self.i += 1
                return out
            if self.s.startswith("for ", self.i):
                raise HclError("for expression")
            if self.peek() == '"':
                key = self.string()
            elif self.peek() == "(":
                self.i = self._skip_parens(self.i)
                key = REF
            else:
                m = _IDENT.match(self.s, self.i)
                if not m:
                    raise HclError(f"bad object key at {self.i}")
                key, self.i = m.group(), m.end()
            self.ws()
            if self.peek() not in ("=", ":"):
                raise HclError(f"expected = or : at {self.i}")
            self.i += 1
            out[key] = self.value()
            self.ws()
            if self.peek() == ",":
                self.i += 1

    def _skip_parens(self, i: int) -> int:
        depth, s = 0, self.s
        while i < len(s):
            if s[i] == '"':
                self.i = i
                self.string()
                i = self.i
                continue
            if s[i] in "([{":
                depth += 1
            elif s[i] in ")]}":
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        raise HclError("unbalanced")

    def identifier(self):
        m = _IDENT.match(self.s, self.i)
        word = m.group()
        if word in ("true", "false", "null") and not self.s[m.end():m.end() + 1].isalnum():
            self.i = m.end()
            return {"true": True, "false": False, "null": None}[word]
        if word == "jsonencode" and self.s[m.end():m.end() + 1] == "(":
            self.i = m.end() + 1
            inner = self.value()
            self.expect(")")
            return {"__json__": inner}
        # reference / function call / splat: skip it as one opaque value
        i = m.end()
        s = self.s
        while i < len(s):
            if s[i] == ".":
                i += 1
                m2 = _IDENT.match(s, i) or re.compile(r"\d+|\*").match(s, i)
                if not m2:
                    break
                i = m2.end()
            elif s[i] in "([":
                i = self._skip_parens(i)
            else:
                break
        self.i = i
        return REF


def parse_value(text: str):
    p = _Parser(text.strip())
    v = p.value()
    p.ws()
    if p.i < len(p.s):
        raise HclError(f"trailing text at {p.i}")
    return v


def parse_value_prefix(text: str) -> tuple[object, int]:
    """Parse a value at the start of ``text``; return (value, end_index)."""
    p = _Parser(text)
    v = p.value()
    return v, p.i
