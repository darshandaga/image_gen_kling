"""Shared Streamlit widgets and API-orchestration glue used across app.py's tabs."""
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


def jewellery_item_inputs(files, key_prefix):
    """Render type + optional description controls for each uploaded jewellery image.

    Each image is auto-analyzed once by Claude (vision) to detect the jewellery type
    and write a short design description, which pre-fills the fields below — the user
    can still edit both before generating. Returns a list of dicts:
    {index, kind, description, placement}."""
    items = []
    cols = st.columns(min(len(files), 4))
    analysis_cache = st.session_state.setdefault("jewellery_analysis", {})
    for i, f in enumerate(files):
        col = cols[i % len(cols)]
        file_bytes = f.getvalue()
        file_hash = hashlib.sha1(file_bytes).hexdigest()[:16]
        with col:
            st.image(f, caption=f"image_{i+1}", width=150)

            if file_hash not in analysis_cache:
                anthropic_key = get_anthropic_key()
                if anthropic_key:
                    with st.spinner("Analyzing jewellery..."):
                        try:
                            analysis_cache[file_hash] = jvision.analyze_jewellery(
                                file_bytes,
                                jvision.guess_media_type(f.name),
                                list(JEWELLERY_TYPES.keys()),
                                api_key=anthropic_key,
                            )
                        except Exception as e:
                            analysis_cache[file_hash] = None
                            st.warning(f"Auto-detect failed, fill in manually: {e}")
                else:
                    analysis_cache[file_hash] = None
                    st.warning("No ANTHROPIC_API_KEY found — fill in the fields manually.")

            analysis = analysis_cache.get(file_hash)
            kind_key = f"{key_prefix}_kind_{file_hash}"
            desc_key = f"{key_prefix}_desc_{file_hash}"
            place_key = f"{key_prefix}_place_{file_hash}"

            if analysis and kind_key not in st.session_state:
                st.session_state[kind_key] = (
                    analysis["kind"] if analysis["kind"] in JEWELLERY_TYPES else "Other"
                )
            if analysis and desc_key not in st.session_state:
                st.session_state[desc_key] = analysis["description"]

            kind = st.selectbox("Type", list(JEWELLERY_TYPES.keys()), key=kind_key)
            description = st.text_input(
                "Short description (optional)",
                placeholder="e.g. diamond flower-cluster, thin gold chain",
                key=desc_key,
            )
            placement = st.text_input(
                "Placement",
                value=JEWELLERY_TYPES[kind],
                key=place_key,
            )
        items.append({"index": i + 1, "kind": kind, "description": description.strip(), "placement": placement.strip()})
    return items


def prompt_override_box(auto_prompt, seed_text, key_prefix):
    """Show an editable preview of the auto-built prompt. Keyed on a hash of the
    structured inputs so it re-seeds with the fresh auto prompt whenever those
    inputs change, instead of silently freezing on a stale value."""
    digest = hashlib.sha1(seed_text.encode("utf-8")).hexdigest()[:10]
    with st.expander("Advanced: view / edit full prompt"):
        return st.text_area(
            "Full prompt", value=auto_prompt, height=280, key=f"{key_prefix}_prompt_override_{digest}",
        )


def run_generation(prompt, images_bytes_list, resolution, aspect_ratio, n, file_prefix):
    api_key = get_api_key()
    if not api_key:
        st.error("No KLING_API_KEY found. Set it in the sidebar.")
        return

    status_box = st.empty()

    def on_status(status):
        status_box.info(f"Task status: {status}")

    try:
        with st.spinner("Submitting task..."):
            tid = kling.submit_omni_image(api_key, prompt, images_bytes_list, resolution, aspect_ratio, n)
        status_box.info(f"Task created: {tid}. Waiting for result...")

        urls = kling.poll_task(api_key, tid, on_status=on_status)
        images = [kling.download_image(u) for u in urls]

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        saved_paths = []
        for i, img_bytes in enumerate(images):
            out_path = os.path.join(OUTPUT_DIR, f"{file_prefix}_{tid}_{i}.png")
            with open(out_path, "wb") as f:
                f.write(img_bytes)
            saved_paths.append(out_path)

        status_box.success(f"Done! Task {tid}")
        cols = st.columns(len(images)) if len(images) > 1 else [st]
        for col, img_bytes, path in zip(cols, images, saved_paths):
            col.image(img_bytes, use_container_width=True)
            with open(path, "rb") as f:
                col.download_button("Download", f.read(), file_name=os.path.basename(path), mime="image/png", key=path)
    except Exception as e:
        status_box.error(f"Failed: {e}")
