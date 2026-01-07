#!/usr/bin/env python3
"""
Neural Battle - Web Visualization Server
Run: python web.py
"""

import argparse
import webbrowser
from pathlib import Path

import uvicorn


def main():
    parser = argparse.ArgumentParser(
        description="Neural Battle Web Visualization Server",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "-p", "--port",
        type=int,
        default=8128
        ,
        help="Server port"
    )

    parser.add_argument(
        "-H", "--host",
        type=str,
        default="0.0.0.0",
        help="Server host"
    )

    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't open browser automatically"
    )

    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )

    args = parser.parse_args()

    # Print banner
    print()
    print("=" * 50)
    print("   Neural Battle - Web Visualization")
    print("=" * 50)
    print()
    print(f"   Server: http://localhost:{args.port}")
    print()
    print("   Controls:")
    print("   - Start Training: Train AI from scratch")
    print("   - Load Model: Load a trained model")
    print("   - Play Demo: Watch trained AI play")
    print()
    print("=" * 50)
    print()

    # Open browser
    if not args.no_browser:
        webbrowser.open(f"http://localhost:{args.port}")

    # Start server
    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
