#!/usr/bin/env python3
"""Packs DubDeck for handing over.

    python build.py

release/dubdeck.py   the one-file edition: server.py with the page and the worklet inside it
release/page.html    the page alone, for hosting where there is no helper (files and the demo only)
release/worklet.js   goes beside page.html
"""

import base64
import os
import textwrap
import zlib

import server

HERE = os.path.dirname(os.path.abspath(__file__))


def read(*parts: str) -> str:
    with open(os.path.join(HERE, *parts), encoding="utf-8") as handle:
        return handle.read()


def pack(text: str) -> str:
    return "\n".join(textwrap.wrap(base64.b64encode(zlib.compress(text.encode(), 9)).decode(), 110))


def main() -> None:
    page = server.compose(read("web", "app.html"), {name: read("web", name) for name in ("engine.js", "app.js")})
    worklet = read("web", "worklet.js")
    source = read("server.py")
    start = 'if __name__ == "__main__":'
    if source.count(start) != 1:
        raise SystemExit("server.py: expected one main guard")
    inside = (
        "# The page and the audio worklet, compressed. Made by build.py from web/; edit those, not this.\n"
        f'EMBEDDED["page"] = """\n{pack(page)}\n"""\n'
        f'EMBEDDED["worklet.js"] = """\n{pack(worklet)}\n"""\n\n\n'
    )
    single = source.replace(start, inside + start)
    out = os.path.join(HERE, "release")
    os.makedirs(out, exist_ok=True)
    for name, text in (("dubdeck.py", single), ("page.html", page), ("worklet.js", worklet)):
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print(f"release/{name}: {len(text.encode()) / 1024:.0f} kB")
    compile(single, "dubdeck.py", "exec")


if __name__ == "__main__":
    main()
