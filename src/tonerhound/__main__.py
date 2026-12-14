"""Executable module entrypoint for tonerhound."""

import sys
from tonerhound.cli import main

if __name__ == "__main__":
    main(sys.argv[1:])
