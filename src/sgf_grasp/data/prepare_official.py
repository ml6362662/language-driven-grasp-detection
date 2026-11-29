"""Prepare the official Grasp-Anything++ split without downloading 1M images.

The base image ZIP is published as two raw byte chunks. This module exposes
them as one seekable remote file using HTTP Range requests, allowing Python's
``zipfile`` module to fetch only images referenced by the official LGD splits.
"""

from __future__ import annotations

import argparse
import binascii
import bisect
import io
import json
import pickle
import re
import shutil
import struct
import threading
import zipfile
import zlib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

DEFAULT_IMAGE_URLS = (
    "https://huggingface.co/datasets/airvlab/Grasp-Anything/resolve/"
    "6b49174/image_part_aa",
    "https://huggingface.co/datasets/airvlab/Grasp-Anything/resolve/"
    "6b49174/image_part_ab",
)
CONTENT_RANGE = re.compile(r"bytes \d+-\d+/(\d+)")


def load_split_groups(paths: Iterable[Path]) -> set[str]:
    groups: set[str] = set()
    for path in paths:
        with path.open("rb") as file:
            payload = pickle.load(file)  # noqa: S301 - pinned upstream split file
        if not isinstance(payload, (list, tuple, set)) or not all(
            isinstance(value, str) for value in payload
        ):
            raise ValueError(f"Expected a sequence of string IDs in {path}")
        groups.update(payload)
    return groups


def scene_ids_from_groups(groups: Iterable[str]) -> set[str]:
    scenes = set()
    for group in groups:
        try:
            scene_id, object_id = group.rsplit("_", 1)
            int(object_id)
        except ValueError as error:
            raise ValueError(f"Invalid '<scene>_<object>' split ID: {group!r}") from error
        scenes.add(scene_id)
    return scenes


def annotation_group(member_name: str) -> str | None:
    stem = Path(member_name).stem
    try:
        scene_id, object_id, part_id = stem.rsplit("_", 2)
        int(object_id)
        int(part_id)
    except ValueError:
        return None
    return f"{scene_id}_{object_id}"


def extract_selected_annotations(
    archive: Path,
    groups: set[str],
    output_dir: Path,
) -> int:
    """Extract annotation members belonging to selected scene-object groups."""

    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            if member.is_dir() or annotation_group(member.filename) not in groups:
                continue
            target = output_dir / Path(member.filename).name
            with source.open(member) as input_file, target.open("wb") as output_file:
                shutil.copyfileobj(input_file, output_file)
            extracted += 1
    if extracted == 0:
        raise RuntimeError(f"No selected annotations found in {archive}")
    return extracted


class SplitRemoteFile(io.RawIOBase):
    """Read several HTTP objects as one seekable byte sequence."""

    def __init__(self, urls: Iterable[str], timeout: float = 120.0) -> None:
        super().__init__()
        self.urls = list(urls)
        if not self.urls:
            raise ValueError("At least one remote part URL is required")
        self.timeout = timeout
        self.session = requests.Session()
        self.resolved_urls: list[str] = []
        self.sizes: list[int] = []
        for url in self.urls:
            resolved_url, size = self._resolve(url)
            self.resolved_urls.append(resolved_url)
            self.sizes.append(size)
        self.starts = []
        offset = 0
        for size in self.sizes:
            self.starts.append(offset)
            offset += size
        self.total_size = offset
        self.position = 0

    def _resolve(self, url: str) -> tuple[str, int]:
        response = self.session.get(
            url,
            headers={"Range": "bytes=0-0"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
        if response.status_code != 206 or match is None:
            raise RuntimeError(f"Server does not support byte ranges for {url}")
        return response.url, int(match.group(1))

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.total_size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if position < 0:
            raise ValueError("Negative seek position")
        self.position = position
        return position

    def _read_part(self, part_index: int, start: int, end: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end}"}
        for attempt in range(2):
            response = self.session.get(
                self.resolved_urls[part_index],
                headers=headers,
                timeout=self.timeout,
            )
            if response.status_code == 206:
                return response.content
            if attempt == 0 and response.status_code in {401, 403}:
                resolved_url, size = self._resolve(self.urls[part_index])
                if size != self.sizes[part_index]:
                    raise RuntimeError("Remote part size changed during extraction")
                self.resolved_urls[part_index] = resolved_url
                continue
            response.raise_for_status()
        raise RuntimeError("Unreachable range retry state")

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.total_size:
            return b""
        remaining = self.total_size - self.position
        requested = remaining if size is None or size < 0 else min(size, remaining)
        chunks = []
        while requested > 0:
            part_index = bisect.bisect_right(self.starts, self.position) - 1
            part_offset = self.position - self.starts[part_index]
            part_available = self.sizes[part_index] - part_offset
            chunk_size = min(requested, part_available)
            chunk = self._read_part(
                part_index,
                part_offset,
                part_offset + chunk_size - 1,
            )
            if len(chunk) != chunk_size:
                raise OSError(f"Expected {chunk_size} bytes, received {len(chunk)}")
            chunks.append(chunk)
            self.position += chunk_size
            requested -= chunk_size
        return b"".join(chunks)

    def close(self) -> None:
        self.session.close()
        super().close()


def extract_selected_images(
    urls: Iterable[str],
    scene_ids: set[str],
    output_dir: Path,
    limit: int | None = None,
    workers: int = 16,
) -> tuple[int, int]:
    """Extract selected scene images from the remotely split image ZIP."""

    if workers <= 0:
        raise ValueError("workers must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    with SplitRemoteFile(urls) as remote, zipfile.ZipFile(remote) as source:
        selected = [
            member
            for member in source.infolist()
            if not member.is_dir()
            and Path(member.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
            and Path(member.filename).stem in scene_ids
        ]
        if limit is not None:
            selected = selected[:limit]
        resolved_urls = tuple(remote.resolved_urls)
        sizes = tuple(remote.sizes)
        starts = tuple(remote.starts)

    thread_state = threading.local()

    def read_range(position: int, size: int) -> bytes:
        session = getattr(thread_state, "session", None)
        if session is None:
            session = requests.Session()
            thread_state.session = session
        chunks = []
        remaining = size
        while remaining > 0:
            part_index = bisect.bisect_right(starts, position) - 1
            part_offset = position - starts[part_index]
            chunk_size = min(remaining, sizes[part_index] - part_offset)
            response = session.get(
                resolved_urls[part_index],
                headers={
                    "Range": f"bytes={part_offset}-{part_offset + chunk_size - 1}"
                },
                timeout=120.0,
            )
            response.raise_for_status()
            if response.status_code != 206 or len(response.content) != chunk_size:
                raise OSError(f"Invalid ranged response for {position=} {size=}")
            chunks.append(response.content)
            position += chunk_size
            remaining -= chunk_size
        return b"".join(chunks)

    def download(member: zipfile.ZipInfo) -> None:
        target = output_dir / Path(member.filename).name
        if target.is_file() and target.stat().st_size == member.file_size:
            return
        if member.flag_bits & 0x1:
            raise RuntimeError(f"Encrypted ZIP member is unsupported: {member.filename}")
        header = read_range(member.header_offset, 30)
        if header[:4] != b"PK\x03\x04":
            raise zipfile.BadZipFile(f"Invalid local header for {member.filename}")
        filename_length, extra_length = struct.unpack_from("<HH", header, 26)
        data_offset = member.header_offset + 30 + filename_length + extra_length
        compressed = read_range(data_offset, member.compress_size)
        if member.compress_type == zipfile.ZIP_STORED:
            payload = compressed
        elif member.compress_type == zipfile.ZIP_DEFLATED:
            payload = zlib.decompress(compressed, -zlib.MAX_WBITS)
        else:
            raise RuntimeError(
                f"Unsupported ZIP compression {member.compress_type}: {member.filename}"
            )
        if len(payload) != member.file_size:
            raise zipfile.BadZipFile(f"Size mismatch for {member.filename}")
        if (binascii.crc32(payload) & 0xFFFFFFFF) != member.CRC:
            raise zipfile.BadZipFile(f"CRC mismatch for {member.filename}")
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(payload)
        temporary.replace(target)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download, member) for member in selected]
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 100 == 0 or index == len(selected):
                print(json.dumps({"images_completed": index, "images_total": len(selected)}))
    return len(selected), len(scene_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-seen", type=Path, required=True)
    parser.add_argument("--test-seen", type=Path, required=True)
    parser.add_argument("--test-unseen", type=Path, required=True)
    parser.add_argument("--instructions-zip", type=Path, required=True)
    parser.add_argument("--positive-zip", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data"))
    parser.add_argument("--image-url", action="append", dest="image_urls")
    parser.add_argument("--image-limit", type=int, help="For connectivity tests only.")
    parser.add_argument("--image-workers", type=int, default=16)
    parser.add_argument("--skip-annotations", action="store_true")
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args()

    seen_groups = load_split_groups([args.train_seen, args.test_seen])
    unseen_groups = load_split_groups([args.test_unseen])
    all_scenes = scene_ids_from_groups(seen_groups | unseen_groups)
    result: dict[str, object] = {
        "seen_groups": len(seen_groups),
        "unseen_groups": len(unseen_groups),
        "scenes": len(all_scenes),
    }
    if not args.skip_annotations:
        for split_name, groups in (("seen", seen_groups), ("unseen", unseen_groups)):
            split_root = args.output_root / "grasp-anything++" / split_name
            result[f"{split_name}_instructions"] = extract_selected_annotations(
                args.instructions_zip,
                groups,
                split_root / "grasp_instructions",
            )
            result[f"{split_name}_positive_grasps"] = extract_selected_annotations(
                args.positive_zip,
                groups,
                split_root / "positive_grasp",
            )
    if not args.skip_images:
        selected, requested = extract_selected_images(
            args.image_urls or DEFAULT_IMAGE_URLS,
            all_scenes,
            args.output_root / "grasp-anything" / "image",
            limit=args.image_limit,
            workers=args.image_workers,
        )
        result["selected_images"] = selected
        result["requested_scenes"] = requested
        if args.image_limit is None and selected != requested:
            raise RuntimeError(
                f"Remote ZIP contained {selected} of {requested} requested scene images"
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
