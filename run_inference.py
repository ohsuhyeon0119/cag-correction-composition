"""Run the contexts through a chat model on OpenRouter, pinned to one provider and quantization.

    python run_inference.py --data data/upstream --out results_llama33_70b.jsonl \\
        --model meta-llama/llama-3.3-70b-instruct --provider deepinfra --quant fp8 \\
        --conditions rebuild,padding,R0,R1,R2,R3,R4,R8,R16 --concurrency 16

Reads the API key from .env (open_router_key=...). Appends one line per question to the
output file and skips questions already answered, so an interrupted run can resume.
Stops by itself when the account runs out of credit (HTTP 402).
"""
import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from generate_dataset import build_prompt

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "meta-llama/llama-3.1-8b-instruct"
HOPS = ["1hop", "2hop"]


def load_key():
    for line in (Path(__file__).parent / ".env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip().lower() in ("open_router_key", "openrouter_api_key"):
            return value.strip().strip("\"'")
    raise SystemExit("no open_router_key in .env")


def call(key, prompt, provider, model=MODEL, quant="bf16", max_retries=8):
    body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                temperature=0, seed=42, max_tokens=24,
                provider=dict(only=[provider], allow_fallbacks=False, quantizations=[quant]))
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.load(resp)
            if "choices" in data:
                return data
            err = str(data.get("error"))
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
            if e.code in (400, 401, 402, 403, 404):
                raise RuntimeError(err)
            retry_after = e.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                time.sleep(int(retry_after))
        except (urllib.error.URLError, TimeoutError) as e:
            err = repr(e)
        time.sleep(min(2 ** attempt, 60))
    raise RuntimeError(f"gave up after {max_retries} tries: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--conditions", default="rebuild")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--provider", default="coreweave")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--limit-pairs", type=int, default=None)
    ap.add_argument("--out", default="results.jsonl")
    args = ap.parse_args()

    data = Path(args.data)
    out_path = data / args.out
    wanted = set(args.conditions.split(","))
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.open()}
    pairs_seen, jobs = [], []
    for line in (data / "contexts.jsonl").open():
        rec = json.loads(line)
        pkey = (rec["kb_id"], rec["pair_id"])
        if pkey not in pairs_seen:
            pairs_seen.append(pkey)
        if args.limit_pairs and pairs_seen.index(pkey) >= args.limit_pairs:
            continue
        if rec["condition"] in wanted:
            jobs += [(rec, hop) for hop in HOPS if f"{rec['id']}|{hop}" not in done]
    print(f"{len(jobs)} requests to run ({len(done)} already done)")
    key, lock, t0, n_ok, n_fail = load_key(), threading.Lock(), time.time(), 0, 0

    out_of_credit = threading.Event()

    def work(rec, hop):
        if out_of_credit.is_set():
            raise RuntimeError("skipped: out of credit")
        start = time.time()
        data = call(key, build_prompt(rec, hop), args.provider, args.model, args.quant)
        return dict(id=f"{rec['id']}|{hop}", kb_id=rec["kb_id"], pair_id=rec["pair_id"],
                    condition=rec["condition"], hop=hop, model=data.get("model"),
                    output=data["choices"][0]["message"]["content"],
                    provider=data.get("provider"), prompt_tokens=data.get("usage", {}).get("prompt_tokens"),
                    seconds=round(time.time() - start, 2))

    with ThreadPoolExecutor(args.concurrency) as pool, out_path.open("a") as f:
        futures = [pool.submit(work, rec, hop) for rec, hop in jobs]
        for fut in as_completed(futures):
            try:
                row = fut.result()
            except Exception as e:  # keep going; failed questions are retried on the next run
                n_fail += 1
                if "HTTP 402" in str(e) and not out_of_credit.is_set():
                    out_of_credit.set()   # stop sending requests; finished rows are already saved
                    print("OUT OF CREDIT: stopping. Re-run the same command after topping up to resume.")
                if "skipped" not in str(e):
                    print("FAILED:", e)
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            n_ok += 1
            if n_ok % 20 == 0:
                print(f"  {n_ok}/{len(jobs)} done, {time.time() - t0:.0f}s elapsed")
    print(f"finished: {n_ok} ok, {n_fail} failed, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
