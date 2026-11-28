"""Tiny helpers so spec files stay readable."""


def md(text: str):
    return ("md", text)


def py(code: str):
    return ("py", code)


def norun(code: str):
    return ("py-norun", code)


def S(h: str, params=None, *body):
    """Section: heading, list of parameter names it explains, then md/py blocks."""
    return {"h": h, "params": list(params or []), "body": list(body)}
