"""Reads Python source for the two scripts beside it: what a file defines, what
each part of it names, and which functions keep a value between calls.

``scripts/affected_tests_map.py`` uses it to turn covered lines into function
names; ``scripts/affected_tests_pick.py`` uses it to tell a changed function
body from a change that runs at import, and to follow a changed name to the
functions that use it. Everything here is by name, never by line number, so a
map built on one commit still reads on the next one.

Standard library only: it runs before anything is installed.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

Target = tuple[str, str]  # (file, name) -- the name is qualified: Class.method
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_MUTATORS = frozenset({"append", "add", "setdefault", "update", "extend", "insert", "appendleft"})
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")


@dataclass
class Def:
    """One function. ``interface`` is its decorators, signature and docstring;
    ``interface_refs`` the names whose values are read when it is defined.
    Names in its annotations count as used by the function, not by the
    definition: they describe what it is given."""

    name: str
    interface: str
    body: str
    refs: set[str]
    interface_refs: set[str]
    lines: set[int]
    cached: bool = False
    stores: set[str] = field(default_factory=set)


@dataclass
class Stmt:
    """One statement that runs when the module is imported. The one a ``def``
    makes has no text: the function itself carries what can change there."""

    binds: set[str]
    refs: set[str]
    text: str
    first: int
    last: int
    is_import: bool = False


@dataclass
class Module:
    path: str
    defs: dict[str, Def] = field(default_factory=dict)
    stmts: list[Stmt] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)  # local name -> dotted
    stars: list[str] = field(default_factory=list)
    names: set[str] = field(default_factory=set)  # bound at module level

    def bound_at(self, line: int) -> set[str]:
        found: set[str] = set()
        for stmt in self.stmts:
            if stmt.first <= line <= stmt.last:
                found |= stmt.binds
        return found


def dotted_of(path: str) -> str:
    stem = path[:-3] if path.endswith(".py") else path
    return stem.removesuffix("/__init__").replace("/", ".")


def _chain(node: ast.Attribute) -> str | None:
    parts = [node.attr]
    inner: ast.AST = node.value
    while isinstance(inner, ast.Attribute):
        parts.append(inner.attr)
        inner = inner.value
    if not isinstance(inner, ast.Name):
        return None
    return ".".join([inner.id, *reversed(parts)])


def _own_nodes(roots: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Every node under ``roots`` except the inside of a nested def or class."""
    todo = list(roots)
    while todo:
        node = todo.pop()
        yield node
        if not isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(node))


def refs_in(roots: Iterable[ast.AST]) -> set[str]:
    """The names used: ``foo``, ``a.b.c``, or ``*.attr`` on something unnamed."""
    found: set[str] = set()
    for node in _own_nodes(roots):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(_chain(node) or f"*.{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 200:
            # A module or a name given as text: import_module, monkeypatch.
            if _DOTTED.fullmatch(node.value):
                found.add(node.value)
    return found


def _bound_in(roots: Iterable[ast.AST]) -> set[str]:
    found: set[str] = set()
    for node in _own_nodes(roots):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.add(node.id)
        elif isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update((a.asname or a.name).split(".")[0] for a in node.names if a.name != "*")
    return found


def _docstring(node: ast.AST) -> str:
    return ast.get_docstring(node, clean=False) or ""  # type: ignore[arg-type]


def _is_doc(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _dump(nodes: Iterable[ast.AST | None]) -> str:
    return "\n".join(ast.dump(n) for n in nodes if n is not None)


def _span(node: ast.AST) -> set[int]:
    return set(range(node.lineno, (node.end_lineno or node.lineno) + 1))  # type: ignore[attr-defined]


def _decorator(node: ast.expr) -> str:
    """``@functools.lru_cache(maxsize=1)`` -> ``functools.lru_cache``."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Attribute):
        return _chain(target) or target.attr
    return target.id if isinstance(target, ast.Name) else ""


class _Reader:
    def __init__(self, module: Module) -> None:
        self.m = module

    def function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str) -> Def:
        name = f"{prefix}{node.name}"
        body = [s for s in node.body if not _is_doc(s)] or node.body
        head = [*node.decorator_list, node.args, node.returns]
        values = [*node.decorator_list, *node.args.defaults, *(v for v in node.args.kw_defaults if v is not None)]
        notes = [a.annotation for a in ast.walk(node.args) if isinstance(a, ast.arg) and a.annotation is not None]
        notes += [node.returns] if node.returns is not None else []
        nested = [n for n in _own_nodes(body) if isinstance(n, (*FUNCTIONS, ast.ClassDef))]
        lines: set[int] = set()
        for stmt in body:
            lines |= _span(stmt)
        own_text = _dump(body)
        d = Def(name, type(node).__name__ + _dump(head) + _docstring(node), own_text,
                refs_in([*body, *notes]), refs_in(values), lines)
        d.cached = any("cache" in _decorator(dec).lower() for dec in node.decorator_list)
        local = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
        declared: set[str] = set()
        assigned: set[str] = set()
        touched: set[str] = set()
        for n in _own_nodes(body):
            if isinstance(n, ast.Global):
                declared.update(n.names)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                assigned.add(n.id)
            elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
                touched.add(n.value.id)
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and n.func.attr in _MUTATORS and isinstance(n.func.value, ast.Name)):
                touched.add(n.func.value.id)
        d.stores = (declared & assigned) | (touched - local - (assigned - declared))
        self.m.defs[name] = d
        for inner in nested:
            if isinstance(inner, ast.ClassDef):
                self.klass(inner, f"{name}.")
                d.lines -= set().union(*(x.lines for k, x in self.m.defs.items() if k.startswith(f"{name}.{inner.name}.")), set())
            else:
                self.function(inner, f"{name}.")
                d.lines -= self.m.defs[f"{name}.{inner.name}"].lines
                d.refs |= self.m.defs[f"{name}.{inner.name}"].interface_refs
        return d

    def klass(self, node: ast.ClassDef, prefix: str) -> None:
        name = f"{prefix}{node.name}"
        head = [*node.decorator_list, *node.bases, *node.keywords]
        self.m.stmts.append(Stmt({name}, refs_in(head), "class " + name + _dump(head) + _docstring(node),
                                 node.lineno, node.lineno))
        for stmt in node.body:
            if isinstance(stmt, FUNCTIONS):
                self.defined(stmt, f"{name}.")
            elif isinstance(stmt, ast.ClassDef):
                self.klass(stmt, f"{name}.")
            elif not _is_doc(stmt):
                binds = {f"{name}.{b}" for b in _bound_in([stmt])} | {name}
                self.m.stmts.append(Stmt(binds, refs_in([stmt]), _dump([stmt]), stmt.lineno, stmt.end_lineno or stmt.lineno))

    def defined(self, node: ast.FunctionDef | ast.AsyncFunctionDef, prefix: str) -> None:
        d = self.function(node, prefix)
        first = min([node.lineno, *(x.lineno for x in node.decorator_list)])
        # The def itself runs at import: its decorators, defaults, annotations.
        self.m.stmts.append(Stmt({d.name}, d.interface_refs, "", first, node.body[0].lineno))

    def imports(self, tree: ast.AST) -> None:
        package = dotted_of(self.m.path) if self.m.path.endswith("__init__.py") else dotted_of(self.m.path).rpartition(".")[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.m.aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = package.split(".")
                    kept = parts[: len(parts) - node.level + 1]
                    base = ".".join([*kept, *([node.module] if node.module else [])])
                for a in node.names:
                    if a.name == "*":
                        self.m.stars.append(base)
                    else:
                        self.m.aliases[a.asname or a.name] = f"{base}.{a.name}"

    def top(self, tree: ast.Module) -> None:
        self.imports(tree)
        for stmt in tree.body:
            if isinstance(stmt, FUNCTIONS):
                self.defined(stmt, "")
            elif isinstance(stmt, ast.ClassDef):
                self.klass(stmt, "")
            elif not _is_doc(stmt):
                last = stmt.end_lineno or stmt.lineno
                binds = _bound_in([stmt])
                self.m.stmts.append(Stmt(binds, refs_in([stmt]), _dump([stmt]), stmt.lineno, last,
                                         isinstance(stmt, (ast.Import, ast.ImportFrom))))
                for inner in _own_nodes([stmt]):  # a def under `if` or `try`
                    if isinstance(inner, FUNCTIONS):
                        self.defined(inner, "")
                    elif isinstance(inner, ast.ClassDef):
                        self.klass(inner, "")
        self.m.names = {b for s in self.m.stmts for b in s.binds}


def read_module(path: str, source: str) -> Module:
    """What ``source`` defines. Raises SyntaxError on a file Python refuses."""
    module = Module(path)
    _Reader(module).top(ast.parse(source))
    for d in module.defs.values():
        d.stores &= module.names
    return module


class Code:
    """The repository's Python files, and who names what in them."""

    def __init__(self, modules: Iterable[Module]) -> None:
        self.modules = {m.path: m for m in modules}
        self.by_dotted = {dotted_of(p): p for p in self.modules}
        self.members: dict[str, set[Target]] = {}
        for path, m in self.modules.items():
            for name in {*m.defs, *m.names}:
                if "." in name:
                    self.members.setdefault(name.rpartition(".")[2], set()).add((path, name))
        self._imports = {p: self.files_named(m) for p, m in self.modules.items()}
        self._uses: dict[Target, set[tuple[str, str | int]]] | None = None

    def _file(self, dotted: str) -> str | None:
        return self.by_dotted.get(dotted)

    def files_named(self, m: Module) -> set[str]:
        found = set()
        for dotted in [*m.aliases.values(), *m.stars]:
            for name in (dotted, dotted.rpartition(".")[0]):
                file = self._file(name)
                if file:
                    found.add(file)
        return found

    def importers(self, files: Iterable[str]) -> set[str]:
        """``files`` and every module that imports one of them, at any depth."""
        todo = list(files)
        reached = set(todo)
        while todo:
            one = todo.pop()
            for path, named in self._imports.items():
                if one in named and path not in reached:
                    reached.add(path)
                    todo.append(path)
        return reached

    def imported_by(self, files: Iterable[str]) -> set[str]:
        """``files`` and every module they import, at any depth."""
        todo = list(files)
        reached = set(todo)
        while todo:
            for path in self._imports.get(todo.pop(), ()):
                if path not in reached:
                    reached.add(path)
                    todo.append(path)
        return reached

    def lookup(self, path: str, name: str, seen: frozenset = frozenset()) -> Target | None:
        """Where the module-level ``name`` of ``path`` is really defined."""
        m = self.modules.get(path)
        if m is None or (path, name) in seen:
            return None
        seen = seen | {(path, name)}
        if name in m.aliases and name not in m.defs:
            hit = self.dotted(m.aliases[name], seen)
            if hit:
                return hit
        if name in m.names or name in m.defs:
            return (path, name)
        for star in m.stars:
            file = self._file(star)
            hit = self.lookup(file, name, seen) if file else None
            if hit:
                return hit
        return None

    def dotted(self, text: str, seen: frozenset = frozenset()) -> Target | None:
        """``pkg.module.Name.attr`` -> the file and the name in it. A module
        itself is ``(file, "")``."""
        parts = text.split(".")
        for cut in range(len(parts), 0, -1):
            file = self._file(".".join(parts[:cut]))
            if file is None:
                continue
            if cut == len(parts):
                return (file, "")
            hit = self.lookup(file, parts[cut], seen)
            if hit is None:
                return None
            rest = ".".join(parts[cut + 1:])
            return (hit[0], f"{hit[1]}.{rest}" if rest and hit[1] else hit[1] or rest)
        return None

    def resolve(self, m: Module, ref: str) -> set[Target]:
        head, _, rest = ref.partition(".")
        last = ref.rpartition(".")[2]
        if head == "*":
            return {("*", last)}
        base = self.lookup(m.path, head)
        if base is None and head in m.aliases:
            base = self.dotted(m.aliases[head])
        if base is None and rest and ref.count("."):
            base_text = self.dotted(ref)
            if base_text:
                return {base_text}
        if base is None:
            return {("*", part) for part in rest.split(".") if part}
        if not rest:
            return {base}
        if base[1] == "":  # a module: its attribute
            hit = self.dotted(f"{dotted_of(base[0])}.{rest}")
            return {hit} if hit else set()
        first = rest.split(".")[0]
        member = (base[0], f"{base[1]}.{first}")
        return {base, member} if first in self.members and member in self.members[first] else {base, ("*", first)}

    def stored_by(self, path: str, place: int) -> set[Target]:
        """Where an import-time statement puts what it made: the names it binds
        and the module variables the functions it names write to."""
        module = self.modules[path]
        stmt = module.stmts[place]
        return {(path, b) for b in stmt.binds} | self.registers(module, stmt.refs)

    def registers(self, module: Module, refs: Iterable[str]) -> set[Target]:
        """The module variables that the functions named by ``refs`` write to."""
        found: set[Target] = set()
        for ref in refs:
            for path, name in self.resolve(module, ref):
                owner = self.modules.get(path)
                if owner is None:
                    continue
                for inner, d in owner.defs.items():
                    if inner == name or inner.startswith(f"{name}."):
                        found |= {(path, v) for v in d.stores}
        return found

    def uses(self) -> dict[Target, set[tuple[str, str | int]]]:
        """Target -> who names it: a function by name, an import-time statement
        by its place in ``Module.stmts``."""
        if self._uses is None:
            found: dict[Target, set[tuple[str, str | int]]] = {}
            for path, m in self.modules.items():
                owners: list[tuple[str | int, set[str]]] = [(d.name, d.refs) for d in m.defs.values()]
                owners += [(i, s.refs) for i, s in enumerate(m.stmts)]
                cache: dict[str, set[Target]] = {}
                for owner, refs in owners:
                    for ref in refs:
                        if ref not in cache:
                            cache[ref] = self.resolve(m, ref)
                        for target in cache[ref]:
                            found.setdefault(target, set()).add((path, owner))
            self._uses = found
        return self._uses

    def users_of(self, target: Target) -> set[tuple[str, str | int]]:
        """Who names ``target``. A member read off an unnamed object counts when
        the reader's module imports the file that defines it, or when nothing
        else in the repository has a member of that name."""
        uses = self.uses()
        found = set(uses.get(target, ()))
        path, name = target
        if "." in name:
            last = name.rpartition(".")[2]
            only_one = len(self.members.get(last, ())) == 1
            for user in uses.get(("*", last), ()):
                if only_one or user[0] == path or path in self._imports[user[0]]:
                    found.add(user)
        return found


def read_tree(root: Path, paths: Iterable[str]) -> Code:
    """Every readable module among ``paths`` (relative to ``root``)."""
    modules = []
    for path in paths:
        file = root / path
        if not path.endswith(".py") or not file.is_file():
            continue
        try:
            modules.append(read_module(path, file.read_text(encoding="utf-8")))
        except (SyntaxError, UnicodeDecodeError) as exc:
            print(f"not read as Python: {path}: {type(exc).__name__}")
    return Code(modules)
