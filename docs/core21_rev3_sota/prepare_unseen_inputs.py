#!/usr/bin/env python3
"""
Deterministic unseen columnar input downloader & extractor for Core 21 SOTA lock.

Supports external reproduction directly via `--seed 2420368647` (derived from Sillok
receipt S-20261204-2349, lineSha256 prefix 9043e50719999507) without requiring any
local Sillok replica file. Internal `--receipt` lookup remains supported as an optional
alternative when a local commitments log is present.

Selection rule (zero human or author cherry-picking):
  S = int(lineSha256[:8], 16) = 2420368647 (from S-20261204-2349)
  - Set A (ClickBench hits):
      * 16 partitions from 0..99 ranked by sha256(f"{S}:cb_part:{p}") ascending (~16M rows = 64 MB/u32 col)
      * ALL 19 INTEGER columns (0 selection bias) + top 12 SMALLINT columns ranked by sha256(f"{S}:cb_col:{col}") ascending = 31 columns
      * Lossless order-preserving signed-to-unsigned mapping: uint32((val + 2**31) & 0xFFFFFFFF)
  - Set B (Public BI Benchmark, CWI official):
      * Top 10 integer columns across public_bi_integer_catalog.json ranked by sha256(f"{S}:pbi:{table}/{col}") ascending
      * Lossless uint32 mapping (NULL -> 0, shifted by +2**31 mod 2**32; SHA-256 recorded for every .u32)
"""
from __future__ import annotations

import argparse
import bz2
import csv
import hashlib
import json
import pathlib
import re
import urllib.request
from typing import List


def read_seed_from_sillok(receipt_id: str, commitments_path: pathlib.Path | None = None) -> tuple[int, str]:
    p = commitments_path or (pathlib.Path.home() / "riscon/seal/replica/commitments.jsonl")
    if not p.is_file():
        raise SystemExit(
            f"Local Sillok commitments log not found at {p}. "
            "For external reproduction, pass --seed 2420368647 directly (from S-20261204-2349)."
        )
    for line in p.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        if obj.get("id") == receipt_id:
            h = obj["lineSha256"]
            return int(h[:8], 16), h
    raise SystemExit(f"Receipt {receipt_id} not found in {p}")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_unseen_plan(
    seed_s: int,
    catalog_dir: pathlib.Path,
    cb_parts: int,
    pbi_cols: int,
) -> tuple[list[int], list[str], list[dict]]:
    cb_cat = json.loads((catalog_dir / "clickbench_integer_catalog.json").read_text(encoding="utf-8"))
    all_cb = cb_cat["all_integer_columns_ordered_by_name_sha256"]
    cb_int32 = sorted([c["column"] for c in all_cb if c["sql_type"] == "INTEGER"])
    cb_small = sorted(
        [c["column"] for c in all_cb if c["sql_type"] == "SMALLINT"],
        key=lambda c: hashlib.sha256(f"{seed_s}:cb_col:{c}".encode()).hexdigest(),
    )[:12]
    selected_cb_cols = cb_int32 + cb_small

    parts = sorted(
        range(100),
        key=lambda p: hashlib.sha256(f"{seed_s}:cb_part:{p}".encode()).hexdigest(),
    )[:cb_parts]

    pbi_cat = json.loads((catalog_dir / "public_bi_integer_catalog.json").read_text(encoding="utf-8"))
    pbi_ranked = sorted(
        pbi_cat["columns_ordered_by_name_sha256"],
        key=lambda c: hashlib.sha256(f"{seed_s}:pbi:{c['table']}/{c['column']}".encode()).hexdigest(),
    )[:pbi_cols]
    return parts, selected_cb_cols, pbi_ranked


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Deterministic unseen ClickBench + Public BI column extractor for Core 21 Rev 3."
    )
    seed_grp = ap.add_mutually_exclusive_group(required=True)
    seed_grp.add_argument(
        "--seed",
        type=int,
        help="Post-seal integer seed S (use 2420368647 for sealed S-20261204-2349 reproduction)",
    )
    seed_grp.add_argument(
        "--receipt",
        help="Optional local Sillok lock receipt ID (e.g. S-20261204-2349) if replica log is present",
    )
    ap.add_argument(
        "--commitments-path",
        type=pathlib.Path,
        default=None,
        help="Optional explicit path to commitments.jsonl when using --receipt",
    )
    ap.add_argument(
        "--catalog-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "inputs",
        help="Directory containing clickbench_integer_catalog.json and public_bi_integer_catalog.json",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory for downloaded shards, extracted .u32 columns, col_list.tsv, and manifest",
    )
    ap.add_argument("--cb-parts", type=int, default=16, help="Number of ClickBench partitions (default 16 = ~16M rows)")
    ap.add_argument("--pbi-cols", type=int, default=10, help="Number of Public BI columns (default 10)")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print deterministic partition and column selection JSON without downloading data",
    )
    args = ap.parse_args()

    if args.seed is not None:
        S = int(args.seed)
        line_sha = None
        receipt_id = "S-20261204-2349" if S == 2420368647 else None
    else:
        S, line_sha = read_seed_from_sillok(args.receipt, args.commitments_path)
        receipt_id = args.receipt

    parts, selected_cb_cols, pbi_ranked = select_unseen_plan(
        seed_s=S,
        catalog_dir=args.catalog_dir,
        cb_parts=args.cb_parts,
        pbi_cols=args.pbi_cols,
    )

    if args.dry_run:
        plan = {
            "receipt_id": receipt_id,
            "lineSha256": line_sha,
            "seed_S": S,
            "clickbench_partitions": parts,
            "clickbench_columns": [f"cb_{c}" for c in selected_cb_cols],
            "public_bi_columns": [
                {
                    "table": c["table"],
                    "column": c["column"],
                    "col": f"pbi_{c['table']}_{c['column']}".replace(" ", "_").replace("/", "_"),
                }
                for c in pbi_ranked
            ],
            "total_columns": len(selected_cb_cols) + len(pbi_ranked),
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.out_dir is None:
        ap.error("--out-dir is required unless --dry-run is specified")

    import numpy as np
    import pyarrow.parquet as pq  # Requires pyarrow in grading venv

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out_dir / "raw_cache"
    col_dir = args.out_dir / "cols_u32"
    raw_dir.mkdir(exist_ok=True)
    col_dir.mkdir(exist_ok=True)

    part_files: List[pathlib.Path] = []
    for p in parts:
        dst = raw_dir / f"hits_{p}.parquet"
        if not dst.exists():
            url = f"https://datasets.clickhouse.com/hits_compatible/athena_partitioned/hits_{p}.parquet"
            print(f"[download] {url}", flush=True)
            urllib.request.urlretrieve(url, dst)
        part_files.append(dst)

    manifest_rows = []
    col_list_lines = []
    for cname in selected_cb_cols:
        chunks = []
        for pf in part_files:
            tbl = pq.read_table(pf, columns=[cname])
            arr = tbl.column(0).to_numpy(zero_copy_only=False).astype(np.int64)
            # Order-preserving lossless map into uint32: shift by +2^31 mod 2^32
            u32 = ((arr + (1 << 31)) & 0xFFFFFFFF).astype(np.uint32)
            chunks.append(u32)
        full = np.concatenate(chunks)
        n = (full.size // 1024) * 1024
        full = full[:n]
        out_p = col_dir / f"cb_{cname}.u32"
        full.tofile(out_p)
        h = sha256_file(out_p)
        manifest_rows.append({"dataset": "ClickBench", "col": f"cb_{cname}", "rows": int(n), "sha256": h})
        col_list_lines.append(f"cb_{cname}\t{out_p.resolve()}")

    # Group Public BI columns by table so each table's first shard is downloaded once
    by_tbl: dict[str, list[dict]] = {}
    for c in pbi_ranked:
        by_tbl.setdefault(c["table"], []).append(c)

    for tbl, cols in by_tbl.items():
        urls_txt = urllib.request.urlopen(cols[0]["data_urls_manifest"], timeout=20).read().decode()
        first_url = [u.strip() for u in urls_txt.splitlines() if u.strip()][0].replace("http://", "https://")
        bz_path = raw_dir / f"pbi_{tbl}_1.csv.bz2"
        if not bz_path.exists():
            print(f"[download] {first_url}", flush=True)
            urllib.request.urlretrieve(first_url, bz_path)
        sql_url = f"https://raw.githubusercontent.com/cwida/public_bi_benchmark/master/benchmark/{tbl}/tables/{tbl}_1.table.sql"
        sql = urllib.request.urlopen(sql_url, timeout=20).read().decode()
        schema_cols = [m.group(1) for line in sql.splitlines() for m in [re.match(r'^\s*"([^"]+)"\s+', line)] if m]
        idx_map = {c["column"]: schema_cols.index(c["column"]) for c in cols if c["column"] in schema_cols}
        bufs = {cname: [] for cname in idx_map}
        with bz2.open(bz_path, "rt", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f, delimiter="|")
            for row in reader:
                for cname, idx in idx_map.items():
                    v = row[idx] if idx < len(row) else ""
                    try:
                        iv = int(v) if v and v != "null" else 0
                    except ValueError:
                        iv = 0
                    bufs[cname].append((iv + (1 << 31)) & 0xFFFFFFFF)
        for cname, vals in bufs.items():
            arr = np.asarray(vals, dtype=np.uint32)
            n = (arr.size // 1024) * 1024
            if n < 1024:
                continue
            arr = arr[:n]
            safe = f"pbi_{tbl}_{cname}".replace(" ", "_").replace("/", "_")
            out_p = col_dir / f"{safe}.u32"
            arr.tofile(out_p)
            h = sha256_file(out_p)
            manifest_rows.append({"dataset": "PublicBI", "table": tbl, "col": safe, "rows": int(n), "sha256": h})
            col_list_lines.append(f"{safe}\t{out_p.resolve()}")

    (args.out_dir / "col_list.tsv").write_text("\n".join(col_list_lines) + "\n", encoding="utf-8")
    manifest = {
        "receipt_id": receipt_id,
        "lineSha256": line_sha,
        "seed_S": S,
        "clickbench_partitions": parts,
        "columns": manifest_rows,
    }
    (args.out_dir / "unseen_input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(manifest_rows)} unseen columns in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
