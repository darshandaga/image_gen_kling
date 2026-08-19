"""Shared Streamlit helpers and API-orchestration glue used by app.py."""
import hashlib
import os

import streamlit as st

from . import jewellery_vision as jvision
from . import kling_core as kling
from .prompts import JEWELLERY_TYPES

OUTPUT_DIR = os.path.join(kling.PROJECT_DIR, "output")


def get_anthropic_key():
    if "anthropic_api_key" not in st.session_state:
        try:
            st.session_state["anthropic_api_key"] = jvision.load_anthropic_key()
        except Exception:
            st.session_state["anthropic_api_key"] = ""
    return st.session_state["anthropic_api_key"]


def get_api_key():
    if "api_key" not in st.session_state:
        try:
            st.session_state["api_key"] = kling.load_api_key()
        except Exception:
            st.session_state["api_key"] = ""
    return st.session_state["api_key"]


def analyze_jewellery_images(images):
    """Auto-detect type + description for each newly attached jewellery image via Claude
    vision, reusing the shared file-hash cache (`jewellery_analysis`) so re-attaching the same
    photo later never re-runs the analysis. `images` is a list of {"name", "bytes"} — plain
    dicts rather than live Streamlit file objects, so callers can stash attachments in session
    state across reruns (e.g. while waiting on a follow-up question) and analyze them later.
    Returns (items, any_failed) where items is a list of {index, kind, description, placement,
    bytes} in attachment order, and any_failed is True if any image fell back to an unanalyzed
    default (no key, or the call failed)."""
    anthropic_key = get_anthropic_key()
    cache = st.session_state.setdefault("jewellery_analysis", {})
    items = []
    any_failed = False
    for i, img in enumerate(images):
        file_bytes = img["bytes"]
        file_hash = hashlib.sha1(file_bytes).hexdigest()[:16]
        if file_hash not in cache:
            if anthropic_key:
                try:
                    cache[file_hash] = jvision.analyze_jewellery(
                        file_bytes, jvision.guess_media_type(img["name"]),
                        list(JEWELLERY_TYPES.keys()), api_key=anthropic_key,
                    )
                except Exception:
                    cache[file_hash] = None
            else:
                cache[file_hash] = None

        analysis = cache.get(file_hash)
        if analysis is None:
            any_failed = True
        kind = analysis["kind"] if analysis and analysis["kind"] in JEWELLERY_TYPES else "Other"
        description = analysis["description"] if analysis else ""
        items.append({
            "index": i + 1,
            "kind": kind,
            "description": description,
            "placement": JEWELLERY_TYPES[kind],
            "bytes": file_bytes,
        })
    return items, any_failed


def decide_turn_references(instruction, references):
    """Run the reattachment decision step for one refinement-chat turn. Returns
    (selected_indices, note). Falls back to no reattachment (with an explanatory note) if
    there are no references to consider, no Anthropic key configured, or the decision call
    fails."""
    if not references:
        return [], "Using only the current image."

    anthropic_key = get_anthropic_key()
    if not anthropic_key:
        return [], "Using only the current image (no ANTHROPIC_API_KEY configured for reference matching)."

    try:
        decision = jvision.decide_reattachment(instruction, references, api_key=anthropic_key)
    except Exception as e:
        return [], f"Using only the current image (reference matching failed: {e})."

    valid_indices = jvision.filter_valid_indices(decision.get("indices", []), len(references))
    return valid_indices, decision.get("note") or "Using only the current image."


def generate_images(
    api_key, prompt, images_bytes_list, resolution, aspect_ratio, n, file_prefix,
    on_task_created=None, on_status=None,
):
    """Submit -> poll -> download -> save. No Streamlit rendering calls.

    `on_task_created(task_id)` fires once, right after submission succeeds.
    `on_status(status)` fires on each poll, same as kling.poll_task.
    Returns (images_bytes_list, saved_paths, task_id).
    """
    tid = kling.submit_omni_image(api_key, prompt, images_bytes_list, resolution, aspect_ratio, n)
    if on_task_created:
        on_task_created(tid)

    urls = kling.poll_task(api_key, tid, on_status=on_status)
    images = [kling.download_image(u) for u in urls]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved_paths = []
    for i, img_bytes in enumerate(images):
        out_path = os.path.join(OUTPUT_DIR, f"{file_prefix}_{tid}_{i}.png")
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        saved_paths.append(out_path)

    return images, saved_paths, tid
