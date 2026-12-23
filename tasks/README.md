# NAS tasks

Two commands, run by hand. Nothing is scheduled, and originals are never modified.

```sh
cd tasks
nix-shell --run "python nas_tasks.py describe --dry-run <folder>..."  # how many images are new
nix-shell --run "python nas_tasks.py describe <folder>..."
nix-shell --run "python nas_tasks.py check <folder>..."
```

- `describe` writes a French description and tags for each image that has none, in an XMP sidecar
  next to it. It never replaces an existing sidecar. It needs the GPU, starts its own Ollama
  container and stops it at the end. The first images take a minute or two while the model loads,
  then about 0.6 s each. Time-lapse frames and screenshots are skipped, see `--skip`.
- `check` lists files that are empty, start with zeros or have large holes filled with zeros, the
  usual traces of an interrupted copy. It samples each file, so small damage goes unseen. In MOV
  and MP4 files it only sees an empty or zeroed start, because cameras pad frames with zeros.

One-time setup: pull `qwen3-vl:8b-instruct` into the `photo-ai_ollama_models` volume.
Afterwards, run the "sidecar" job in Immich to load the new descriptions.

Tests: `nix-shell --run "python -m pytest"`.
