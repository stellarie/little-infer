"""Start the teacher without the persona template.

The plan for the retry says the persona must not reach the answers. `start-momo.sh`
prints its exact command with `--show`; this tool copies that command, removes
`--chat-template-file` and `--chat-template-kwargs`, and sets the port and the
parallel slot count. Every other argument stays, and the momo directory is not edited.

The momo directory comes from `--momo-dir` or the `MOMO_DIR` environment variable.

The model's own chat template comes from the GGUF metadata, so removing the
template file is what removes the persona.

    uv run --project data python data/distill_momo_launch.py --momo-dir ~/momo --dry-run
    MOMO_DIR=~/momo uv run --project data python data/distill_momo_launch.py \\
        --log data/raw/distill/momo-8093.log
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

DROPPED = ("--chat-template-file", "--chat-template-kwargs")
GIT_BASH = Path("C:/Program Files/Git/bin/bash.exe")


def show_command(momo: Path) -> list:
    """The command `start-momo.sh --show` prints, as an argument list."""
    if sys.platform == "win32":
        return _show_command_win32(momo)
    return _show_command_posix(momo)


def _show_command_posix(momo: Path) -> list:
    out = subprocess.run(["bash", "start-momo.sh", "--show"], cwd=momo,
                         capture_output=True, text=True, check=True).stdout
    command = shlex.split(out)
    if not command:
        raise SystemExit("start-momo.sh --show printed nothing")
    return command


def _show_command_win32(momo: Path) -> list:
    bash = str(GIT_BASH) if GIT_BASH.exists() else "bash"
    env = {**os.environ, "CHERE_INVOKING": "1"}
    out = subprocess.run([bash, "-lc", "bash start-momo.sh --show"], cwd=momo, env=env,
                         capture_output=True, text=True, check=True).stdout
    command = [part.strip('"') for part in shlex.split(out, posix=False) if part.strip('"')]
    if not command:
        raise SystemExit("start-momo.sh --show printed nothing")
    return command


def rewrite(args: list, port: int, parallel: int) -> list:
    """Drop the persona flags, then set the port and the slot count."""
    out = []
    i = 0
    while i < len(args):
        if args[i] in DROPPED:
            i += 2  # the flag and its value
            continue
        if args[i] == "--port":
            out += ["--port", str(port)]
            i += 2
            continue
        if args[i] == "-np":
            out += ["-np", str(parallel)]
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--log", type=Path, default=Path("data/raw/distill/momo-8093.log"))
    ap.add_argument("--momo-dir", type=Path,
                    default=Path(os.environ["MOMO_DIR"]) if "MOMO_DIR" in os.environ else None,
                    help="directory that holds start-momo.sh (default: $MOMO_DIR)")
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = ap.parse_args()
    if args.momo_dir is None:
        ap.error("pass --momo-dir or set MOMO_DIR")

    command = rewrite(show_command(args.momo_dir.expanduser()), args.port, args.parallel)
    if "--chat-template-file" in command or "--chat-template-kwargs" in command:
        sys.exit("the persona flags survived the rewrite")
    if str(args.parallel) not in command or str(args.port) not in command:
        sys.exit("the port or the parallel count did not land")
    if args.dry_run:
        print(" ".join(command))
        return
    args.log.parent.mkdir(parents=True, exist_ok=True)
    popen_kwargs = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
    else:
        popen_kwargs["start_new_session"] = True
    with open(args.log, "wb") as f:
        proc = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT,
                                **popen_kwargs)
    print(f"started pid {proc.pid}; log {args.log}")


if __name__ == "__main__":
    main()
