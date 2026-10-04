"""Model paths: a local directory, or a Hugging Face Hub id fetched into the local HF cache.

A registry `path` (or `tokenizer`) is a Hub id when it looks like `org/name` and is not an existing directory under
the project root. The driver downloads such a model once, before its first run, into the HF cache (`$HF_HOME`), and
gives lm-eval the local snapshot. With `HF_HUB_OFFLINE=1` nothing is downloaded and only the cache is used. An optional
`revision` (branch, tag or commit) pins the snapshot; without it the Hub's `main` is taken, which can move.
"""
from __future__ import annotations

import os
import re

from .paths import proj

HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


def is_hub_id(p: str) -> bool:
    return not os.path.isabs(p) and not os.path.isdir(proj(p)) and bool(HUB_ID.match(p))


def local_path(p: str, revision: str | None = None, download: bool = False,
               allow_patterns: list[str] | None = None) -> str:
    """The local directory of a model. A local path comes back as os.path.abspath(proj(p)), the exact string the
    driver has always passed to lm-eval (output folders are named after it). A Hub id comes back as its cached
    snapshot, downloaded first when `download` is true and the Hub is reachable."""
    if not is_hub_id(p):
        return os.path.abspath(proj(p))
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError, RepositoryNotFoundError
    if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
        download = False       # offline: the cache is all there is. Asking the Hub about a pinned commit raises instead
    try:
        return snapshot_download(p, revision=revision, local_files_only=not download, allow_patterns=allow_patterns)
    except GatedRepoError:
        raise SystemExit(f"{p} is gated: accept its terms on the Hub page, then log in (`hf auth login`, or set HF_TOKEN)")
    except RepositoryNotFoundError:
        raise SystemExit(f"{p}: no such model on the Hub (or a private one: log in first), and no such directory under "
                         f"the project root ({proj(p)})")
    except LocalEntryNotFoundError:
        if os.environ.get("HF_HUB_OFFLINE"):
            why = "HF_HUB_OFFLINE is set: unset it to let the driver download the model"
        elif not download:
            why = "it has not been downloaded yet (the driver downloads it before the first run)"
        else:
            why = "the Hub cannot be reached"
        at = f" at revision {revision}" if revision else ""
        raise SystemExit(f"{p}{at} is not in the local HF cache and {why}")
    except Exception as e:  # noqa: BLE001  e.g. an incomplete snapshot in offline mode
        raise SystemExit(f"{p}: {type(e).__name__}: {e}")
