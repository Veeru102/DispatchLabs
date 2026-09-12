"""``dispatch-api`` — start the control plane."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dispatch-api", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="restart on source changes")
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        print(
            'uvicorn is not installed. Install the web extra:\n  pip install -e ".[web]"',
            file=sys.stderr,
        )
        return 1

    uvicorn.run(
        "dispatch_sim.api.app:app", host=args.host, port=args.port, reload=args.reload
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
