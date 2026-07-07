import argparse
import math
import os
from pathlib import Path

import numpy as np
import xxhash


def fixed_width_vecs(path, dtype):
    raw = np.memmap(path, dtype=np.int32, mode="r")
    dim = int(raw[0])
    rows = raw.size // (dim + 1)
    records = raw.reshape(rows, dim + 1)
    return records[:, 1:].view(dtype), rows, dim


def read_u8bin(path):
    with open(path, "rb") as f:
        rows = int(np.fromfile(f, dtype=np.uint32, count=1)[0])
        cols = int(np.fromfile(f, dtype=np.uint32, count=1)[0])
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8, shape=(rows, cols))
    return data, rows, cols


def hash_table(dim, domain, g):
    table = np.empty((dim, domain), dtype=np.uint8)
    for k in range(dim):
        for value in range(domain):
            table[k, value] = xxhash.xxh32(str(value), seed=k).intdigest() % g
    return table


def olh_perturb(codes, table, g, p_minus_q, rng):
    dims = np.arange(codes.shape[1])
    hashed = table[dims[None, :], codes]
    random_y = rng.integers(0, g, size=codes.shape, dtype=np.uint8)
    keep = rng.random(size=codes.shape) <= p_minus_q
    return np.where(keep, hashed, random_y).astype(np.uint8)


def build_olh_codes(clean_codes, out_path, limit, table, g, epsilon, chunk_size, seed):
    count = clean_codes.shape[0] if limit is None else min(limit, clean_codes.shape[0])
    dim = clean_codes.shape[1]
    out = np.memmap(out_path, dtype=np.uint8, mode="w+", shape=(count, dim))
    exp_eps = math.exp(epsilon)
    p = exp_eps / (exp_eps + g - 1)
    q = 1.0 / (exp_eps + g - 1)
    rng = np.random.default_rng(seed)
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        clean = np.asarray(clean_codes[start:end], dtype=np.uint8)
        out[start:end] = olh_perturb(clean, table, g, p - q, rng)
        out.flush()
        print(f"OLH encoded {end}/{count}", flush=True)
    return p, q


def topk_from_scores(best_ids, best_scores, cand_ids, cand_scores, topk):
    ids = np.concatenate([best_ids, cand_ids])
    scores = np.concatenate([best_scores, cand_scores])
    keep = np.argpartition(scores, -topk)[-topk:]
    keep = keep[np.argsort(scores[keep])[::-1]]
    return ids[keep], scores[keep]


def search(base_olh, query_codes, gt, table, p, q, topk, query_limit, chunk_size):
    query_count = query_codes.shape[0] if query_limit is None else min(query_limit, query_codes.shape[0])
    dims = np.arange(query_codes.shape[1])
    total_correct = 0
    total = query_count * topk
    for qi in range(query_count):
        q_code = np.asarray(query_codes[qi], dtype=np.uint8)
        q_hash = table[dims, q_code]
        best_ids = np.empty(0, dtype=np.int64)
        best_scores = np.empty(0, dtype=np.float32)
        for start in range(0, base_olh.shape[0], chunk_size):
            end = min(start + chunk_size, base_olh.shape[0])
            matches = np.asarray(base_olh[start:end] == q_hash[None, :], dtype=np.float32).sum(axis=1)
            scores = (matches - base_olh.shape[1] * q) / (p - q)
            ids = np.arange(start, end, dtype=np.int64)
            take = min(topk, scores.size)
            local = np.argpartition(scores, -take)[-take:]
            best_ids, best_scores = topk_from_scores(
                best_ids, best_scores, ids[local], scores[local], topk
            )
        gt_topk = set(int(x) for x in np.asarray(gt[qi, :topk], dtype=np.int64))
        total_correct += sum(1 for idx in best_ids[:topk] if int(idx) in gt_topk)
        print(
            f"query={qi + 1}/{query_count} recall_so_far={total_correct / ((qi + 1) * topk):.6f}",
            flush=True,
        )
    return total_correct / total


def main():
    parser = argparse.ArgumentParser(
        description="Extended-RaBitQ original 4-bit codes followed by OLH reports, then OLH-code retrieval."
    )
    parser.add_argument("dataset")
    parser.add_argument("--epsilon", type=float, default=3.0)
    parser.add_argument("--g", type=int, default=None)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--base-limit", type=int, default=10000)
    parser.add_argument("--query-limit", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.base_limit == 0:
        args.base_limit = None
    if args.query_limit == 0:
        args.query_limit = None

    root = Path("./data") / args.dataset
    base_code_path = root / f"{args.dataset}_exrabitq4_base_codes.u8bin"
    query_code_path = root / f"{args.dataset}_exrabitq4_query_codes.u8bin"
    gt_path = root / f"{args.dataset}_groundtruth.ivecs"

    base_codes, base_rows, dim = read_u8bin(base_code_path)
    query_codes, query_rows, query_dim = read_u8bin(query_code_path)
    gt, gt_rows, gt_dim = fixed_width_vecs(gt_path, np.int32)
    if dim != query_dim:
        raise ValueError(f"base dim {dim} != query dim {query_dim}")
    if args.topk > gt_dim:
        raise ValueError(f"topk {args.topk} exceeds groundtruth width {gt_dim}")

    g = args.g if args.g is not None else int(round(math.exp(args.epsilon))) + 1
    if g > 255:
        raise ValueError("g must fit uint8 storage")

    base_count = base_rows if args.base_limit is None else min(args.base_limit, base_rows)
    query_count = query_rows if args.query_limit is None else min(args.query_limit, query_rows)
    out_path = root / (
        f"{args.dataset}_base_4bit_olh_eps{args.epsilon:g}_g{g}_n{base_count}.u8"
    )
    log_path = Path("./build") / (
        f"test_olh4bit_{args.dataset}_eps{args.epsilon:g}_g{g}_n{base_count}_q{query_count}.log"
    )
    os.makedirs(log_path.parent, exist_ok=True)

    exp_eps = math.exp(args.epsilon)
    p = exp_eps / (exp_eps + g - 1)
    q = 1.0 / (exp_eps + g - 1)
    table = hash_table(dim, 16, g)
    if args.rebuild or not out_path.exists():
        print(f"Building OLH reports: {out_path}", flush=True)
        p, q = build_olh_codes(
            base_codes, out_path, base_count, table, g, args.epsilon, args.chunk_size, args.seed
        )

    base_olh = np.memmap(out_path, dtype=np.uint8, mode="r", shape=(base_count, dim))
    recall = search(
        base_olh, query_codes, gt, table, p, q, args.topk, query_count, args.chunk_size
    )

    with open(log_path, "w") as f:
        f.write("Run config:\n")
        f.write(f"  dataset={args.dataset}\n")
        f.write(f"  base_count={base_count}\n")
        f.write(f"  query_count={query_count}\n")
        f.write(f"  dimension={dim}\n")
        f.write("  quantizer=Extended-RaBitQ original 4-bit total code\n")
        f.write(f"  olh=epsilon={args.epsilon:g} g={g} domain=16 seed={args.seed}\n")
        f.write(f"  base_code_path={base_code_path}\n")
        f.write(f"  query_code_path={query_code_path}\n")
        f.write(f"  gt_path={gt_path}\n")
        f.write(f"  olh_code_path={out_path}\n")
        f.write(f"recall@{args.topk}={recall}\n")
    print(f"recall@{args.topk}={recall}")
    print(f"log={log_path}")


if __name__ == "__main__":
    main()
