"""`icl-taskgen` command line. Subcommands are added as the steps land."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="icl-taskgen", description=__doc__)
    parser.add_subparsers(dest="command", required=True)
    parser.parse_args()


if __name__ == "__main__":
    main()
