"""The server's name before 0.8.0: server/neo_server.py. Kept for 0.8 and 0.9; 0.10.0 drops it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import neo_server  # noqa: E402

if __name__ == "__main__":
    print("neo: server/solo_server.py is now called server/neo_server.py; the old name works until 0.10.0", file=sys.stderr, flush=True)
    neo_server.main()
else:
    sys.modules[__name__] = neo_server  # import solo_server gives the same module
