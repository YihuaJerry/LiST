from __future__ import annotations

import pathlib
from typing import Iterable, List, Optional


IMAGE_PREFIX_CACHE = {}
IMAGE_BASENAME_CACHE = {}


def _filename_aliases(filename: str) -> List[str]:
    aliases: List[str] = []
    seen = set()

    def add_alias(candidate: str) -> None:
        text = str(candidate).strip()
        if text and text not in seen:
            seen.add(text)
            aliases.append(text)

    add_alias(filename)
    lower_name = str(filename).lower()
    if not lower_name.startswith("test_"):
        add_alias(f"test_{filename}")
    if lower_name.startswith("test_") and len(filename) > 5:
        add_alias(filename[5:])
    return aliases


def resolve_image_path(image_file: str, image_folder: Optional[str], data_path: Optional[str] = None) -> str:
    raw_image_path = pathlib.Path(str(image_file))
    if raw_image_path.is_absolute() and raw_image_path.is_file():
        return str(raw_image_path)

    normalized_image_file = str(image_file).strip()
    relative_candidates: List[pathlib.Path] = []
    seen_relative_candidates = set()

    def add_relative_candidate(candidate: pathlib.Path) -> None:
        candidate_key = str(candidate)
        if candidate_key and candidate_key not in seen_relative_candidates:
            seen_relative_candidates.add(candidate_key)
            relative_candidates.append(candidate)

    def add_relative_candidate_variants(candidate: pathlib.Path) -> None:
        add_relative_candidate(candidate)
        parts = list(candidate.parts)
        if not parts:
            return

        alias_roots = {parts[0]}
        suffix_aliases = (
            "_withlabel",
            "-withlabel",
            "_images",
            "-images",
            "_image",
            "-image",
        )
        for suffix in suffix_aliases:
            if parts[0].endswith(suffix):
                trimmed_root = parts[0][:-len(suffix)]
                if trimmed_root:
                    alias_roots.add(trimmed_root)

        filename_aliases = _filename_aliases(parts[-1])
        middle_parts = parts[1:-1]
        for alias_root in alias_roots:
            for filename_alias in filename_aliases:
                add_relative_candidate(pathlib.Path(alias_root, *middle_parts, filename_alias))

    add_relative_candidate_variants(raw_image_path)
    if normalized_image_file.startswith("./"):
        add_relative_candidate_variants(pathlib.Path(normalized_image_file[2:]))

    expanded_relative_candidates = list(relative_candidates)
    for candidate in expanded_relative_candidates:
        parts = list(candidate.parts)
        for start_idx in range(1, len(parts)):
            add_relative_candidate_variants(pathlib.Path(*parts[start_idx:]))

    root_candidates: List[pathlib.Path] = []
    seen_roots = set()

    def add_root(root: Optional[pathlib.Path]) -> None:
        if root is None:
            return
        try:
            resolved_root = root.resolve()
        except FileNotFoundError:
            resolved_root = root
        root_key = str(resolved_root)
        if root_key not in seen_roots:
            seen_roots.add(root_key)
            root_candidates.append(resolved_root)

    if image_folder:
        image_root = pathlib.Path(str(image_folder))
        add_root(image_root)
        add_root(image_root / "process")
        for parent in image_root.parents:
            add_root(parent)

    if data_path:
        data_root = pathlib.Path(str(data_path)).parent
        add_root(data_root)
        for parent in data_root.parents:
            add_root(parent)

    tried_paths = []
    for root in root_candidates:
        for relative_path in relative_candidates:
            candidate = root / relative_path
            tried_paths.append(str(candidate))
            if candidate.is_file():
                return str(candidate)

    for root in root_candidates:
        for relative_path in relative_candidates:
            parts = relative_path.parts
            if len(parts) < 2:
                continue
            cache_key = (str(root), parts[0])
            cached_prefix_dir = IMAGE_PREFIX_CACHE.get(cache_key)
            if cached_prefix_dir is None and cache_key not in IMAGE_PREFIX_CACHE:
                found_prefix_dir = None
                try:
                    for matched_path in root.rglob(parts[0]):
                        if matched_path.is_dir() and matched_path.name == parts[0]:
                            found_prefix_dir = matched_path
                            break
                except (OSError, RuntimeError):
                    found_prefix_dir = None
                IMAGE_PREFIX_CACHE[cache_key] = str(found_prefix_dir) if found_prefix_dir else None
                cached_prefix_dir = IMAGE_PREFIX_CACHE[cache_key]

            if cached_prefix_dir:
                candidate = pathlib.Path(cached_prefix_dir).joinpath(*parts[1:])
                tried_paths.append(str(candidate))
                if candidate.is_file():
                    return str(candidate)

    basename_candidates = _filename_aliases(raw_image_path.name)
    for root in root_candidates:
        root_key = str(root)
        if "MM-MergeBench" not in root_key:
            continue

        basename_index = IMAGE_BASENAME_CACHE.setdefault(root_key, {})
        for basename in basename_candidates:
            if basename not in basename_index:
                candidate_path = None
                try:
                    for matched_path in root.rglob(basename):
                        if matched_path.is_file():
                            candidate_path = str(matched_path)
                            break
                except (OSError, RuntimeError):
                    candidate_path = None
                basename_index[basename] = candidate_path
            candidate_path = basename_index.get(basename)
            if candidate_path:
                tried_paths.append(candidate_path)
                return candidate_path

    tried_preview = tried_paths[:10]
    raise FileNotFoundError(
        "Unable to resolve image file "
        f"{image_file!r}. Tried: {tried_preview}"
    )


def resolve_image_path_with_fallbacks(
    image_file: str,
    image_folder: Optional[str],
    data_paths: Optional[Iterable[Optional[str]]] = None,
) -> str:
    candidate_data_paths: List[Optional[str]] = [None]
    seen_data_paths = {None}
    for data_path in data_paths or []:
        normalized = str(data_path).strip() if data_path is not None else ""
        candidate = normalized or None
        if candidate in seen_data_paths:
            continue
        seen_data_paths.add(candidate)
        candidate_data_paths.append(candidate)

    last_error: Optional[FileNotFoundError] = None
    for candidate_data_path in candidate_data_paths:
        try:
            return resolve_image_path(
                image_file,
                image_folder=image_folder,
                data_path=candidate_data_path,
            )
        except FileNotFoundError as exc:
            last_error = exc
            continue

    if last_error is not None:
        raise last_error
    raise FileNotFoundError(f"Unable to resolve image field: {image_file}")
