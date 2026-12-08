"""Index build: version of an index. (The build itself comes with the EDGAR download step.)"""

import hashlib
import json


def index_version(
    tickers: list[str], years: list[int], size: int, overlap: int, model_sha256: str
) -> str:
    args = {
        "tickers": sorted(tickers),
        "years": sorted(years),
        "size": size,
        "overlap": overlap,
        "model_sha256": model_sha256,
    }
    return hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:12]
