"""Discover and batch-process photos, tracking state in PostgreSQL."""

import asyncio
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image
from PIL.ExifTags import TAGS as EXIF_TAGS
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn

from photo_ai.album_engine import AlbumEngine, PhotoMeta
from photo_ai.config import Settings
from photo_ai.db import Database
from photo_ai.immich_client import ImmichClient
from photo_ai.vector_store import VectorStore
from photo_ai.processors.clip import ClipProcessor
from photo_ai.processors.florence import FlorenceProcessor
from photo_ai.processors.faces import FaceProcessor
from photo_ai.processors.ollama import OllamaProcessor
from photo_ai.processors.xmp import XmpWriter

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tiff", ".tif", ".bmp"}

console = Console()


def _discover(settings: Settings) -> list[Path]:
    photos = []
    for base in settings.photos_paths:
        for root, _, files in os.walk(base):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                    photos.append(p)
    return sorted(photos)


async def _unload_ollama(base_url: str, model: str) -> None:
    """Tell Ollama to evict the model immediately so GPU is free for fast-scan."""
    async with httpx.AsyncClient() as client:
        try:
            await client.post(
                base_url.rstrip("/") + "/api/generate",
                json={"model": model, "keep_alive": 0},
                timeout=10.0,
            )
        except Exception:
            pass


def _extract_taken_at(path: Path) -> datetime | None:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            for tag_id, value in exif.items():
                if EXIF_TAGS.get(tag_id) == "DateTimeOriginal":
                    return datetime.strptime(str(value), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class PhotoScanner:
    def __init__(self, settings: Settings, db: Database, vector_store: VectorStore):
        self._settings = settings
        self._db = db
        self._vs = vector_store
        # full tier: keep GPU free for Ollama (7b needs ~14 GB); run Florence+CLIP on CPU
        offload_device = "cpu" if settings.quality_tier == "full" else None
        self._clip = ClipProcessor(device=offload_device)
        self._florence = FlorenceProcessor(settings.florence_model, device=offload_device)
        self._faces = FaceProcessor(settings.face_similarity_threshold)
        self._xmp = XmpWriter()
        self._ollama = OllamaProcessor(settings.ollama_url, settings.ollama_model) if settings.quality_tier == "full" else None

    def _discover(self) -> list[Path]:
        return _discover(self._settings)

    async def _process_one(self, path: Path) -> dict:
        stat = path.stat()
        mtime = stat.st_mtime
        sha256 = await asyncio.to_thread(_sha256, path)

        if self._settings.incremental and await self._db.is_processed(str(path), mtime, sha256):
            return {"skipped": True}

        # Florence-2: caption + tags + OCR
        result = await asyncio.to_thread(self._florence.process, path)
        caption = result["caption"]
        tags = result["tags"]
        ocr_text = result.get("ocr_text")

        # Optional: richer caption via Qwen2.5-VL (non-fatal, falls back to Florence-2)
        if self._ollama:
            try:
                caption = await asyncio.to_thread(self._ollama.caption, path)
            except Exception as e:
                console.print(f"[yellow]Ollama failed for {path.name}, using Florence-2 caption: {e}[/yellow]")

        # CLIP embedding → Qdrant
        embedding = await asyncio.to_thread(self._clip.embed_image, path)
        await self._vs.upsert(str(path), embedding, {"caption": caption, "tags": tags})

        # Face detection
        detected = await asyncio.to_thread(self._faces.detect, path)
        face_names: list[str] = []
        stored_faces = []
        for face in detected:
            all_faces = await self._db.list_face_clusters()
            # Simple nearest-neighbour matching against stored embeddings
            # Full clustering happens offline; here we just store for later
            stored_faces.append({"bbox": face.bbox, "confidence": face.confidence})

        # XMP sidecar (best-effort — skipped on read-only mounts)
        try:
            await asyncio.to_thread(
                self._xmp.write,
                path,
                caption=caption,
                tags=tags,
                people=face_names or None,
                ocr_text=ocr_text,
            )
        except Exception:
            pass

        taken_at = await asyncio.to_thread(_extract_taken_at, path)

        # Persist to DB
        await self._db.upsert_photo(
            str(path), mtime, sha256,
            caption=caption, tags=tags, faces=stored_faces, ocr_text=ocr_text,
            taken_at=taken_at,
        )

        return {"caption": caption, "tags": tags, "faces": len(detected)}

    async def run(
        self,
        full: bool = False,
        progress_callback: Callable[[int, int, str], None] | None = None,
        report_url: str | None = None,
    ) -> dict:
        photos = self._discover()
        total = len(photos)
        done = 0
        errors = 0

        console.print(f"[bold green]Found {total} photos[/bold green]")

        if full:
            # Force reprocess everything
            self._settings.incremental = False

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing...", total=total)

            for path in photos:
                try:
                    result = await self._process_one(path)
                    if not result.get("skipped"):
                        done += 1
                except Exception as e:
                    errors += 1
                    console.print(f"[red]Error processing {path}: {e}[/red]")

                progress.advance(task)
                processed = total - photos.index(path) - 1

                if progress_callback:
                    progress_callback(total - processed, total, str(path))

        summary = {"total": total, "processed": done, "errors": errors}

        if self._settings.immich_url and self._settings.immich_api_key:
            immich = ImmichClient(
                self._settings.immich_url,
                self._settings.immich_api_key,
                self._settings.immich_path_prefix,
            )
            try:
                rows = await self._db.list_all_photos()
                metas = [
                    PhotoMeta(
                        path=r["path"],
                        caption=r["caption"] or "",
                        tags=r["tags"] if isinstance(r["tags"], list) else json.loads(r["tags"] or "[]"),
                        taken_at=r["taken_at"],
                        asset_id=r["immich_asset_id"],
                    )
                    for r in rows
                ]
                engine = AlbumEngine(immich)
                album_result = await engine.run(metas)
                # Cache resolved asset IDs to avoid re-fetching next run
                for meta in metas:
                    if meta.asset_id:
                        await self._db.update_immich_asset_id(meta.path, meta.asset_id)
                summary["albums"] = album_result
            finally:
                await immich.close()

        if report_url:
            try:
                async with httpx.AsyncClient() as client:
                    await client.post(report_url, json=summary, timeout=10)
            except Exception:
                pass

        return summary


FAST_BATCH_SIZE = 8


class FastScanner:
    """Pass 1 — Florence-2 + CLIP + InsightFace on GPU, batched (Ollama evicted first)."""

    def __init__(self, settings: Settings, db: Database, vector_store: VectorStore):
        self._settings = settings
        self._db = db
        self._vs = vector_store
        self._clip = ClipProcessor()
        self._florence = FlorenceProcessor(settings.florence_model)
        self._faces = FaceProcessor(settings.face_similarity_threshold)
        self._xmp = XmpWriter()

    async def _process_batch(self, paths: list[Path]) -> tuple[int, int]:
        # Filter already-processed
        pending = []
        for path in paths:
            try:
                stat = path.stat()
            except OSError as e:
                console.print(f"[yellow]Skip inaccessible: {path.name}: {e}[/yellow]")
                continue
            if await self._db.is_processed_fast(str(path), stat.st_mtime):
                continue
            sha256 = await asyncio.to_thread(_sha256, path)
            pending.append((path, stat.st_mtime, sha256))

        if not pending:
            return 0, 0

        # Filter out files PIL can't open (e.g. corrupted or unsupported formats)
        readable = []
        for item in pending:
            path = item[0]
            try:
                with Image.open(path) as img:
                    img.verify()
                readable.append(item)
            except Exception:
                console.print(f"[yellow]Skip unreadable: {path.name}[/yellow]")
        pending = readable

        if not pending:
            return 0, 0

        batch_paths = [p for p, _, _ in pending]

        florence_results = await asyncio.to_thread(self._florence.process_batch, batch_paths)
        embeddings = await asyncio.to_thread(self._clip.embed_images, batch_paths)

        done = errors = 0
        for i, (path, mtime, sha256) in enumerate(pending):
            try:
                result = florence_results[i]
                caption, tags, ocr_text = result["caption"], result["tags"], result.get("ocr_text")

                await self._vs.upsert(str(path), embeddings[i], {"caption": caption, "tags": tags})

                detected = await asyncio.to_thread(self._faces.detect, path)
                stored_faces = [{"bbox": f.bbox, "confidence": f.confidence} for f in detected]

                try:
                    await asyncio.to_thread(self._xmp.write, path, caption=caption, tags=tags, people=None, ocr_text=ocr_text)
                except Exception:
                    pass

                taken_at = await asyncio.to_thread(_extract_taken_at, path)
                await self._db.upsert_photo(
                    str(path), mtime, sha256,
                    caption=caption, tags=tags, faces=stored_faces, ocr_text=ocr_text,
                    taken_at=taken_at,
                )
                done += 1
            except Exception as e:
                errors += 1
                console.print(f"[red]Error {path.name}: {e}[/red]")

        return done, errors

    async def run(self, limit: int | None = None) -> dict:
        await _unload_ollama(self._settings.ollama_url, self._settings.ollama_model)

        photos = _discover(self._settings)
        if limit:
            photos = photos[:limit]
        total = len(photos)
        done = errors = 0

        console.print(f"[bold green]Pass 1 (fast/GPU, batch={FAST_BATCH_SIZE}): {total} photos[/bold green]")

        batches = [photos[i:i + FAST_BATCH_SIZE] for i in range(0, total, FAST_BATCH_SIZE)]

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), TaskProgressColumn(), TimeRemainingColumn(), console=console) as progress:
            task = progress.add_task("starting...", total=total)
            for batch in batches:
                b_done, b_errors = await self._process_batch(batch)
                done += b_done
                errors += b_errors
                progress.advance(task, advance=len(batch))
                progress.update(task, description=f"[cyan]{batch[-1].name[:55]}")

        return {"total": total, "processed": done, "errors": errors}


class OllamaScanner:
    """Pass 2 — Ollama captioning for all photos not yet captioned (ollama_done=False)."""

    def __init__(self, settings: Settings, db: Database, vector_store: VectorStore):
        self._settings = settings
        self._db = db
        self._vs = vector_store
        self._ollama = OllamaProcessor(settings.ollama_url, settings.ollama_model)
        self._xmp = XmpWriter()

    async def run(self, limit: int | None = None) -> dict:
        paths = await self._db.list_pending_ollama()
        if limit:
            paths = paths[:limit]
        total = len(paths)
        done = errors = 0

        console.print(f"[bold green]Pass 2 (Ollama/{self._settings.ollama_model}): {total} photos[/bold green]")

        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), TaskProgressColumn(), TimeRemainingColumn(), console=console) as progress:
            task = progress.add_task("starting...", total=total)
            for path_str in paths:
                path = Path(path_str)
                caption = ""
                try:
                    caption = await asyncio.to_thread(self._ollama.caption, path)
                    await self._db.update_ollama_caption(path_str, caption)
                    # Update XMP sidecar so Immich reads the Ollama caption during metadata extraction
                    try:
                        await asyncio.to_thread(self._xmp.write, path, caption=caption)
                    except Exception:
                        pass
                    done += 1
                except Exception as e:
                    errors += 1
                    console.print(f"[red]Ollama failed {path.name}: {e}[/red]")

                preview = caption.replace("\n", " ")[:60] if caption else "failed"
                progress.update(task, description=f"[cyan]{path.name[:35]}[/cyan] {preview}")
                progress.advance(task)

        summary: dict = {"total": total, "captioned": done, "errors": errors}

        if self._settings.immich_url and self._settings.immich_api_key:
            immich = ImmichClient(
                self._settings.immich_url,
                self._settings.immich_api_key,
                self._settings.immich_path_prefix,
            )
            try:
                rows = await self._db.list_all_photos()
                metas = [
                    PhotoMeta(
                        path=r["path"],
                        caption=r["caption"] or "",
                        tags=r["tags"] if isinstance(r["tags"], list) else json.loads(r["tags"] or "[]"),
                        taken_at=r["taken_at"],
                        asset_id=r["immich_asset_id"],
                    )
                    for r in rows
                ]
                engine = AlbumEngine(immich)
                album_result = await engine.run(metas)
                for meta in metas:
                    if meta.asset_id:
                        await self._db.update_immich_asset_id(meta.path, meta.asset_id)
                summary["albums"] = album_result
            finally:
                await immich.close()

        return summary
