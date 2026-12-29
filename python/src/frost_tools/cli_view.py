"""frost-view: sort candidate cutouts in a browser."""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

from frost_tools.catalog import LabelStore
from frost_tools.viewer import CutoutSource, PngSource, Server, Viewer


def _port(value: str) -> int:
    number = int(value)
    if not 0 <= number <= 65535:
        raise argparse.ArgumentTypeError("must be from 0 to 65535")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frost-view",
        description="Sort the candidate cutouts of frost into real, RFI and "
        "ambiguous, in a browser.",
    )
    parser.add_argument(
        "input",
        nargs="*",
        help="manifest, .h5 files, a directory of them or a CSV catalogue",
    )
    parser.add_argument(
        "--png-dir",
        metavar="DIR",
        help="sort the PNG plots in DIR instead of cutouts",
    )
    parser.add_argument(
        "--recursive", action="store_true", help="search directories in depth"
    )
    parser.add_argument(
        "--fetch-csv",
        nargs="+",
        metavar="CSV",
        help="FETCH results: results_<model>.csv files or fetch_summary.csv",
    )
    parser.add_argument(
        "--labels-db",
        type=Path,
        metavar="FILE",
        help="label database [frost_labels.sqlite beside the input]",
    )
    parser.add_argument(
        "--png-out-dir",
        type=Path,
        metavar="DIR",
        help="where the S key saves plots [frost_plots beside the input]",
    )
    parser.add_argument("--port", type=_port, default=8765, help="[8765]")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if bool(args.input) == bool(args.png_dir):
        parser.error("give cutouts or --png-dir")
    opened = []
    try:
        first = Path(args.png_dir or args.input[0])
        beside = first if first.is_dir() else first.parent
        make = PngSource if args.png_dir else CutoutSource
        source = make(
            args.png_dir or args.input,
            args.fetch_csv,
            recursive=args.recursive,
        )
        opened.append(source)
        if not source.ids:
            raise ValueError("there are no candidates in the input")
        labels = LabelStore(args.labels_db or beside / "frost_labels.sqlite")
        opened.append(labels)
        viewer = Viewer(
            source, labels, args.png_out_dir or beside / "frost_plots"
        )
        server = Server(viewer, args.port)
    except (OSError, ValueError) as error:
        for item in opened:
            item.close()
        print(f"frost-view: {error}", file=sys.stderr)
        return 2
    port, host = server.port, socket.gethostname()
    print(f"{len(viewer)} candidates, labels in {labels.path}")
    print(f"Open http://localhost:{port}")
    print("From another computer, first run there:")
    print(f"  ssh -N -L {port}:127.0.0.1:{port} {host}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        viewer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
