"""The helper processes' side of the talk with the window (the other side: Process in app.py): one JSON object per line.
Importing this takes stdin and stdout for the messages, for good: only programs of their own may do it. Whatever else is printed goes
to stderr, which the window writes to a log."""
import json, os, sys, threading

OUT = os.fdopen(os.dup(1), "w", encoding="utf8", buffering=1); os.dup2(2, 1); sys.stdout = sys.stderr
# on Windows a thread waiting on stdin blocks every library and child process that only looks at that handle: they get an empty one
IN = os.fdopen(os.dup(0), "r", encoding="utf8"); _nul = os.open(os.devnull, os.O_RDONLY); os.dup2(_nul, 0)


def send(event, **kw):
    OUT.write(json.dumps(dict(event=event, **kw)) + "\n"); OUT.flush()


def end_with_window():
    """for a program that is told nothing after its start: end at once when the window closes stdin or is gone"""
    threading.Thread(target=lambda: (IN.read(), os._exit(0)), daemon=True).start()
