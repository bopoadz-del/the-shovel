"""The address a route function answers at, for tests that hold the page's paths."""
from __future__ import annotations


def served(app, function) -> tuple:
    """(method, path, the functions it depends on) of the one route ``function`` answers."""
    (route,) = [r for r in app.routes if getattr(r, "endpoint", None) is function]
    (method,) = route.methods
    return method, route.path, {d.call for d in route.dependant.dependencies}
