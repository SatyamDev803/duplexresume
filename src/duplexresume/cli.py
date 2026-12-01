"""`duplexresume-server`: the session-restore server on the real PersonaPlex model (GPU).

    duplexresume-server --port 8998 --max-pinned-frames 512 \
        --snapshot-dir /tmp/snapshots --metrics-log logs/server.jsonl
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from aiohttp import web

from duplexresume.models import DEFAULT_REPO, load_bundle, voice_prompt_dir
from duplexresume.server import SessionServer, seed_all
from duplexresume.session_store import SessionStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="duplexresume-server")
    parser.add_argument("--host", default="localhost", help="localhost: server and client share one container")
    parser.add_argument("--port", type=int, default=8998)
    parser.add_argument("--max-pinned-frames", type=int, default=512)
    parser.add_argument("--snapshot-dir", type=Path, default=Path("snapshots"))
    parser.add_argument("--metrics-log", type=Path, default=Path("logs/server.jsonl"))
    parser.add_argument("--voice-prompt-dir", type=Path, help="default: NVIDIA's voices from the HF repo")
    parser.add_argument("--hf-repo", default=DEFAULT_REPO)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-sessions", type=int, default=4)
    parser.add_argument("--session-ttl-s", type=float, default=900.0)
    parser.add_argument(
        "--no-save", action="store_true",
        help="never save sessions: a standby that only restores snapshots another server wrote to --snapshot-dir",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    with torch.no_grad():
        seed_all(42424242)  # as PersonaPlex's server does at startup
        voices = args.voice_prompt_dir or voice_prompt_dir(args.hf_repo)
        bundle = load_bundle(args.hf_repo, args.device, args.max_pinned_frames)
    server = SessionServer(
        bundle,
        SessionStore(max_sessions=args.max_sessions, ttl_s=args.session_ttl_s),
        snapshot_dir=args.snapshot_dir,
        max_pinned_frames=args.max_pinned_frames,
        metrics_log=args.metrics_log,
        voice_prompt_dir=Path(voices),
        save_sessions=not args.no_save,
    )
    torch.set_grad_enabled(False)  # the model only runs inference
    web.run_app(server.make_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
