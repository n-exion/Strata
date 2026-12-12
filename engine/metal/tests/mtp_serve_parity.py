"""Compare Qwen4 Ultra Metal MTP paths on a resident M5 Max with model files.

Pass the engine command with model arguments after the script name. For example,
python3 mtp_serve_parity.py ./strata --pack ... --native ... --mtp ... --spec 3
For CTest set QWEN4_ULTRA_TEST_DIR to the qwen4-35b-a3b model directory.
This integration probe uses stdin/stdout only. It starts one engine at a time.
"""
import os
from pathlib import Path
import subprocess
import sys


# Qwen4 chat tokens. Mix extended rows with punctuation and ASCII.
EN = [7734, 264, 12654, 4536, 24141, 449, 436, 34810, 6297, 440, 4821, 6813, 321, 9989]
JA = [161607, 104647, 200920, 18602, 5205, 195266, 127865, 19054, 194010, 247502,
      116862, 28452, 247359, 15685, 161736, 151279, 172808, 1710]


def chat(body):
    return ",".join(map(str, [248045, 846, 198, *body, 248046, 198, 248045, 74455, 198]))


def read(proc):
    line = proc.stdout.readline()
    if not line or line.startswith("ERR"):
        raise RuntimeError(line or "engine stopped unexpectedly")
    return line.split()


def single(proc, prompt, count, first_piece=None):
    print("GEN", count, prompt, file=proc.stdin, flush=True)
    tokens = []
    while True:
        row = read(proc)
        if row[0] == "PP" and first_piece is not None:
            if int(row[1]) != first_piece:
                raise RuntimeError(f"expected first piece of {first_piece} rows, got {row}")
            first_piece = None
        if row[0] == "T":
            tokens.append(int(row[1]))
        elif row[0] == "DONE":
            if first_piece is not None or not tokens or len(tokens) != int(row[1]):
                raise RuntimeError(row)
            return tokens, int(row[8]), int(row[6])


def batch(proc):
    prompts = [chat(EN), chat(JA), chat(JA + [198, 16, 13, 198] + EN)]
    tokens = [[], [], []]
    for slot, prompt in enumerate(prompts):
        print("BGEN", slot, 64, prompt, file=proc.stdin, flush=True)
    admitted = 0
    done = set()
    while len(done) < 3:
        row = read(proc)
        if row[0] == "T":
            tokens[admitted].append(int(row[1]))
        elif row[0] == "BADM":
            if row[1:] != [str(admitted), "1"]:
                raise RuntimeError(row)
            admitted += 1
        elif row[0] == "BT":
            tokens[int(row[1])].append(int(row[2]))
        elif row[0] == "BDONE":
            done.add(int(row[1]))
    if any(len(t) < 2 for t in tokens):
        raise RuntimeError("missing batch generation")
    return tokens


def check_yield(proc):
    # No other slot is decoding. A new request can still ask for slot 0.
    prompt = chat([17, 13] + JA * 170)
    print("GEN", 8, prompt, file=proc.stdin)
    print("BYIELD 0", file=proc.stdin, flush=True)
    yielded = None
    while True:
        row = read(proc)
        if row[0] == "YIELDED":
            yielded = row[1:]
        if row[0] == "DONE":
            if yielded != ["0", "1024"]:
                raise RuntimeError(f"expected BYIELD at 1024, got {yielded}")
            return


def run(cmd, joined, cache, chunk, tail=False, packed=False):
    enabled = str(int(joined))
    env = dict(os.environ, STRATA_METAL_STREAM="0", STRATA_BATCH_MTP="1",
               STRATA_METAL_MTP_CHAIN=enabled, STRATA_METAL_MTP_FUSED=enabled,
               STRATA_METAL_LAZY_FOLD=enabled, STRATA_METAL_PROMPT_CHUNK=str(chunk),
               STRATA_METAL_HC_PACK=str(int(packed)))
    args = [*cmd, "--serve", "--greedy", "--batch", "3", "--suffix-draft", "0",
            "--prompt-cache", "4" if cache else "0"]
    if tail:
        args += ["--prompt-cache-tail", "--prompt-cache-every", "4096"]
    results = {}
    with subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            while read(proc)[0] != "READY":
                pass
            if cache:
                check_yield(proc)
            results["solo"], _, accepted = single(proc, chat(JA), 64)
            if not accepted:
                raise RuntimeError("no accepted draft for joined projections")
            results["batch"] = batch(proc)
            results["after batch"] = single(proc, chat(EN), 64)[0]
            # A short remainder below 32 rows would deliberately disable grouping.
            # Check the first actual boundary in addition to the environment setting.
            long_prompt = chat([19] + (JA * 256)[:4608 - 9])
            results[4608] = single(proc, long_prompt, 16, 1024 if cache else chunk)[0]
            # The first draft can see the last 2051 rows. Cross a complete
            # eight-row group and a complete 1024-row chunk on either side.
            for n in (2051, 2058, 2059, 3074, 3075):
                prompt = chat([16 + n % 10] + (JA * 180)[:n - 9])
                results[n] = single(proc, prompt, 16)[0]
            single(proc, chat(EN), 8)
            replay, reused, _ = single(proc, prompt, 16)
            if cache and not reused:
                raise RuntimeError("checkpoint restore was not exercised")
            if replay != results[3075]:
                raise RuntimeError("multilingual replay differs")
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
    if proc.returncode:
        raise RuntimeError(proc.returncode)
    return results


def ctest_command(exe):
    root = os.environ.get("QWEN4_ULTRA_TEST_DIR")
    if not root:
        print("SKIP: set QWEN4_ULTRA_TEST_DIR to run the Qwen4 Ultra model test")
        sys.exit(77)
    root = Path(root).resolve()
    pack = root / "metal" / "ultra"
    model = pack / "Ultra.gguf"
    os.environ.update(STRATA_HC_Q8="1", STRATA_METAL_DENSE_Q8="1", STRATA_METAL_F16="1",
                      STRATA_PREFILL_CPU_SHARE="0")
    return [exe, "--pack", pack / "pack", "--native", model, "--native-dense-gguf", model,
            "--ple-gguf", root / "Qwen4-35B-A3B-PLE-Q8_0.gguf", "--expert-profile", pack / "profile.bin",
            "--expert-cache", "64", "--mmap-experts", "--prefill", "auto", "--max-context", "8192",
            "--mtp", pack / "mtp" / "rt", "--spec", "3"]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = ctest_command(sys.argv[2]) if sys.argv[1] == "--ctest" else sys.argv[1:]
    baseline = run(cmd, joined=False, cache=False, chunk=1024)
    for chunk, cache, tail, packed in [(1024, False, False, False), (4096, False, False, True),
                                       (4096, True, False, False), (4096, True, True, False)]:
        config = f"chunk={chunk}, cache={cache}, tail={tail}, packed={packed}"
        actual = run(cmd, True, cache, chunk, tail, packed)
        for case in baseline:
            if baseline[case] != actual[case]:
                sys.exit(f"MTP token mismatch in {case}, {config}")
        print(f"Qwen4 MTP parity passed, {config}", flush=True)
