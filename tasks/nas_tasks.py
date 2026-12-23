"""On-demand NAS tasks: describe images in French, find damaged media. Originals are never modified."""

import argparse
import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import escape

DESCRIBED = {".jpg", ".jpeg", ".png", ".webp"}
MEDIA = DESCRIBED | {".rw2", ".tif", ".tiff", ".mp4", ".mov", ".mkv", ".m4v", ".avi"}
SKIPPED_DIRS = {"secrets", ".trash"}
MODEL = "qwen3-vl:8b-instruct"
CONTAINER = "photo-ai-tasks-ollama"
URL = "http://127.0.0.1:11435"
SAMPLE = 4096
# Uniform areas of a healthy JPEG also give zeros, but in shorter runs.
JPEG_HOLE = 65536
# Cameras pad MOV and MP4 frames with zeros, so holes there mean nothing.
PADDED_VIDEO = {".mov", ".mp4", ".m4v"}

PROMPT = """Décris cette image. Réponds en JSON.
description : une phrase factuelle en français, 25 mots maximum, qui dit ce qu'on voit : sujet, action, lieu. N'écris ni « photo de » ni la date, et n'identifie personne.
mots : 2 à 6 mots-clés français, noms communs au singulier, en minuscules, pour retrouver cette image dans une recherche. Uniquement ce qui est clairement visible. Si tu hésites sur un mot, ne le mets pas."""
SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "mots": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
    },
    "required": ["description", "mots"],
}
ENGLISH = re.compile(r"\b(the|with|at|near|people|and|of|in a)\b", re.I)
SIDECAR = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{description}</rdf:li></rdf:Alt></dc:description>
<dc:subject><rdf:Bag>{tags}</rdf:Bag></dc:subject>
</rdf:Description></rdf:RDF></x:xmpmeta>
<?xpacket end="w"?>
"""


def media_files(folders: list[Path], extensions: set[str]) -> Iterator[Path]:
    for folder in folders:
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS)
            for name in sorted(files):
                if Path(name).suffix.lower() in extensions:
                    yield Path(root, name)


def sidecar_of(image: Path) -> Path:
    return image.with_name(image.name + ".xmp")


def without_description(folders: list[Path], skip: re.Pattern[str]) -> list[Path]:
    return [
        path
        for path in media_files(folders, DESCRIBED)
        if not skip.search(str(path)) and not sidecar_of(path).exists() and path.stat().st_size > 0
    ]


def write_sidecar(image: Path, description: str, tags: list[str]) -> None:
    items = "".join(f"<rdf:li>{escape(tag)}</rdf:li>" for tag in tags)
    with open(sidecar_of(image), "x", encoding="utf8") as file:
        file.write(SIDECAR.format(description=escape(description), tags=items))


def parse_answer(content: str) -> tuple[str, list[str]]:
    answer = json.loads(content)
    description = answer["description"].strip()
    if not description or ENGLISH.search(description):
        raise ValueError("empty or not French")
    words = (word.strip().lower() for word in answer["mots"])
    tags = list(dict.fromkeys(word for word in words if 1 < len(word) < 31))[:6]
    return description[:1].upper() + description[1:], tags


def encoded(path: Path) -> str:
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((768, 768))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode()


def ask_model(image: Path) -> tuple[str, list[str]]:
    body = {
        "model": MODEL,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "keep_alive": "30m",
        "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": 220},
        "messages": [{"role": "user", "content": PROMPT, "images": [encoded(image)]}],
    }
    request = urllib.request.Request(
        f"{URL}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return parse_answer(json.load(response)["message"]["content"])


def describe_one(image: Path) -> str | None:
    error = ""
    for _ in range(2):
        try:
            write_sidecar(image, *ask_model(image))
            return None
        except FileExistsError:
            return None
        except (OSError, ValueError, KeyError) as exc:
            error = f"{type(exc).__name__}: {exc}"
    return error[:160]


def start_model() -> None:
    subprocess.run(
        ["docker", "run", "--rm", "-d", "--name", CONTAINER, "--device", "nvidia.com/gpu=all",
         "--memory", "8g", "-p", "127.0.0.1:11435:11434", "-v", "photo-ai_ollama_models:/root/.ollama",
         # llama-server's prompt cache otherwise grows until the memory limit kills the container.
         "-e", "LLAMA_ARG_CACHE_RAM=0", "-e", "OLLAMA_NUM_PARALLEL=4", "ollama/ollama:0.40.25"],
        check=True, stdout=subprocess.DEVNULL,
    )
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{URL}/api/version", timeout=2).close()
            return
        except OSError:
            time.sleep(1)
    raise RuntimeError("the model server did not start")


def describe(folders: list[Path], skip: re.Pattern[str], limit: int | None, dry_run: bool) -> int:
    images = without_description(folders, skip)[:limit]
    print(f"{len(images)} images without a description", flush=True)
    if dry_run or not images:
        return 0
    failed = 0
    # Without this, a plain kill skips the finally block and leaves the model on the GPU.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        start_model()
        with ThreadPoolExecutor(4) as pool:
            for count, (image, error) in enumerate(zip(images, pool.map(describe_one, images)), 1):
                if error:
                    failed += 1
                    print(f"FAILED {image}: {error}", flush=True)
                if count % 100 == 0:
                    print(f"{count}/{len(images)}", flush=True)
    finally:
        subprocess.run(["docker", "stop", CONTAINER], check=False, stdout=subprocess.DEVNULL)
    print(f"{len(images) - failed} described, {failed} failed")
    return 1 if failed else 0


def jpeg_has_hole(content: bytes) -> bool:
    """Ignore what follows the end-of-image marker: phones and cameras pad the file with zeros."""
    position = 2
    while content[position : position + 1] == b"\xff" and content[position + 1] != 0xDA:
        position += 2 + int.from_bytes(content[position + 2 : position + 4], "big")
    end = content.find(b"\xff\xd9", position)
    return end < 0 or content.find(bytes(JPEG_HOLE), position, end) >= 0


def damage(path: Path) -> str | None:
    size = path.stat().st_size
    extension = path.suffix.lower()
    if size == 0:
        return "empty"
    with open(path, "rb") as file:
        head = file.read(SAMPLE)
        if not any(head):
            return "starts with zeros"
        if extension in {".jpg", ".jpeg"} and not head.startswith(b"\xff\xd8"):
            return "not a JPEG"
        if extension in PADDED_VIDEO:
            return None
        holes = 0
        for tenth in range(1, 10):
            file.seek(size * tenth // 10)
            block = file.read(SAMPLE)
            holes += len(block) == SAMPLE and not any(block)
    if holes and extension in {".jpg", ".jpeg"} and not jpeg_has_hole(path.read_bytes()):
        return None
    # A single empty sample is common in raw and TIFF files.
    if holes > 1 or (holes and extension in {".jpg", ".jpeg"}):
        return "holes filled with zeros"
    return None


def check(folders: list[Path]) -> int:
    files = list(media_files(folders, MEDIA))
    with ThreadPoolExecutor(16) as pool:
        found = [(path, reason) for path, reason in zip(files, pool.map(damage, files)) if reason]
    for path, reason in found:
        print(f"{reason}\t{path}")
    print(f"{len(files)} files checked, {len(found)} suspect")
    return 1 if found else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    describe_parser = commands.add_parser("describe", help="write French XMP sidecars for new images")
    describe_parser.add_argument("--skip", type=re.compile, default=re.compile(r"voie lactée|screenshots", re.I),
                                 help="regex of paths to leave out (time-lapse frames, screenshots)")
    describe_parser.add_argument("--limit", type=int)
    describe_parser.add_argument("--dry-run", action="store_true")
    check_parser = commands.add_parser("check", help="list empty or zero-filled media")
    for command in (describe_parser, check_parser):
        command.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    missing = [str(folder) for folder in args.folders if not folder.is_dir()]
    if missing:
        parser.error(f"not a folder: {', '.join(missing)}")
    if args.command == "check":
        return check(args.folders)
    return describe(args.folders, args.skip, args.limit, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
