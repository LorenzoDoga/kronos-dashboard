"""Avvia la dashboard: python run_server.py [--symbol BTCUSDT] [--port 8000]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kronosdash.server import main  # noqa: E402

if __name__ == "__main__":
    main()
