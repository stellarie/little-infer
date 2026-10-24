"""Start the teacher without the persona template.

The plan for the retry says the persona must not reach the answers. `start-momo.sh`
prints its exact command with `--show`; this tool copies that command, removes
`--chat-template-file` and `--chat-template-kwargs`, and sets the port and the
parallel slot count. Every other argument stays, and `~/momo/` is not edited.

The model's own chat template comes from the GGUF metadata, so removing the
template file is what removes the persona.

    uv run --project data python data/distill_momo_launch.py --dry-run
    uv run --project data python data/distill_momo_launch.py --log data/raw/distill/momo-8093.log
"""
import argparse
import subprocess
import sys
from pathlib import Path

BASH = Path("C:/Program Files/Git/bin/bash.exe")
MOMO = Path("C:/Users/Stella/momo")
DROPPED = ("--chat-template-file", "--chat-template-kwargs")


def show_command(bash=BASH, momo=MOMO) -> list:
    """The command `start-momo.sh --show` prints, as an argument list."""
    out = subprocess.run([str(bash), "-lc", f"cd /c/{'Users/Stella/momo'} && ./start-momo.sh --show"],
                         capture_output=True, text=True, check=True).stdout
    line = " ".join(out.split())
    if not line:
        raise SystemExit("start-momo.sh --show printed nothing")
    # shlex would eat the Windows backslashes, and no printed argument holds a space.
    return [part.strip('"') for part in line.split(" ") if part.strip('"')]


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
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = ap.parse_args()

    command = rewrite(show_command(), args.port, args.parallel)
    if "--chat-template-file" in command or "--chat-template-kwargs" in command:
        sys.exit("the persona flags survived the rewrite")
    if str(args.parallel) not in command or str(args.port) not in command:
        sys.exit("the port or the parallel count did not land")
    if args.dry_run:
        print(" ".join(command))
        return
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log, "wb") as f:
        proc = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    print(f"started pid {proc.pid}; log {args.log}")


if __name__ == "__main__":
    main()
