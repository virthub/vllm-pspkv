# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Audit the installed A2 SDK's UB-to-L1 implementations for hidden GM staging.

An absent marker means unknown, never proof of a direct hardware channel.
"""

import argparse
import hashlib
import json
from pathlib import Path

import regex as re


def audit(root):
    relative = Path(
        "aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_data_copy_impl.h"
    )
    path = root / relative
    data = path.read_text()
    records = []
    for match in re.finditer(r"void (DataCopy(?:Pad)?UB2L1\w*)\(", data):
        name = match.group(1)
        start = match.start()
        end = data.index("\ntemplate <", start)
        body = data[start:end]
        gm_staging = (
            "AllocUB" in body
            and "ScmDataCopy" in body
            and ("copy_ubuf_to_gm" in body or "DataCopyPadUB2GMImpl" in body)
        )
        records.append(
            {
                "function": name,
                "first_line": data[:start].count("\n") + 1,
                "gm_staging_confirmed": gm_staging,
                "source": body,
            }
        )
    return {
        "sdk_root": str(root.resolve()),
        "source_path": str(relative),
        "source_sha256": hashlib.sha256(data.encode()).hexdigest(),
        "implementations": records,
        "direct_transport_proven": False,
        "decision": "standard_transport_uses_gm"
        if len(records) >= 2 and all(r["gm_staging_confirmed"] for r in records)
        else "unknown",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.sdk_root)
    args.output.write_text(json.dumps(result, indent=2))
    print(result["decision"])


if __name__ == "__main__":
    main()
