# Copyright (c) 2026 CyberAgent, Inc.
# This source code is licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

import json
import os
import sys
from typing import Any, cast


def load_result(path: str) -> dict[str, Any]:
    """
    Load the first line from the specified jsonl file and return it as a dict.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if not isinstance(data, dict):
                raise ValueError(f"Invalid row type in file: {path}")
            return cast(dict[str, Any], data)
    raise ValueError(f"No data in file: {path}")


def main(input_jsonl_path: str, output_path: str | None = None) -> None:
    # Calculate ensemble average for each row
    input_dir = os.path.dirname(input_jsonl_path)
    input_file = os.path.basename(input_jsonl_path)
    output_dir = os.path.join(input_dir, "kan")
    # Result file paths for each model
    result_files = [
        os.path.join(
            output_dir,
            str(i + 1),
            f"{os.path.splitext(input_file)[0]}_result.{input_file.split('.')[-1]}",
        )
        for i in range(4)
    ]

    # Load all rows for each model
    all_results = []  # all_results[model][row]
    for path in result_files:
        if not os.path.exists(path):
            print(f"[ERROR] {path}: File not found", file=sys.stderr)
            sys.exit(1)
        with open(path, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
            all_results.append(lines)

    # Check number of rows
    num_lines = len(all_results[0])
    for i, model_lines in enumerate(all_results):
        if len(model_lines) != num_lines:
            print(
                f"[ERROR] Number of rows does not match in model {i + 1}",
                file=sys.stderr,
            )
            sys.exit(1)

    # Ensemble weights for Proposed-KAN (#1-#4)
    weights = {
        "CE": [0.65, 0.00, 0.25, 0.10],
        "CU": [0.00, 0.35, 0.35, 0.30],
        "PC": [0.55, 0.00, 0.30, 0.15],
        "PQ": [0.15, 0.55, 0.15, 0.15],
    }

    def get_value(result: dict[str, Any], key: str) -> float:
        return float(result.get(key, 0.0))

    # Output file path (use --output if specified)
    if not output_path:
        output_path = os.path.join(input_dir, "input_result.jsonl")
    with open(output_path, "w", encoding="utf-8") as fout:
        for row in range(num_lines):
            results = [all_results[j][row] for j in range(4)]
            ensemble = {}
            for metric in ["PQ", "PC", "CE", "CU"]:
                ws = weights[metric]
                vals = [get_value(results[j], metric) for j in range(4)]
                ensemble[metric] = sum([ws[j] * vals[j] for j in range(4)])

            sample_id = (
                results[0].get("Sample") or results[0].get("sample_id") or "unknown"
            )
            data_path = (
                results[0].get("data_path") or results[0].get("data_Path") or "unknown"
            )
            file_exists = (
                results[0].get("file_exists") or results[0].get("file_exist") or False
            )
            output = {
                "sample_id": sample_id,
                "data_path": data_path,
                "file_exists": file_exists,
                "model": "KAN #1-#4 (Ensemble)",
                "PQ": ensemble["PQ"],
                "PC": ensemble["PC"],
                "CE": ensemble["CE"],
                "CU": ensemble["CU"],
            }
            fout.write(json.dumps(output, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input jsonl file")
    parser.add_argument("--output", required=False, help="Output jsonl file")
    args = parser.parse_args()
    if not args.input:
        print(
            f"Usage: python {sys.argv[0]} --input <input_jsonl_file> [--output <output_jsonl_file>]",
            file=sys.stderr,
        )
        sys.exit(1)
    main(args.input, args.output)
