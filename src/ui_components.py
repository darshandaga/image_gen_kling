"""Shared Streamlit widgets and API-orchestration glue used across app.py's tabs."""
import hashlib
import os

import streamlit as st

from . import jewellery_vision as jvision
from . import kling_core as kling
from .prompts import JEWELLERY_TYPES, build_turn_context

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


def _spinner_status_callbacks():
    """Shared spinner/status-box UI feedback for a generate_images call. Returns
    (on_task_created, on_status, status_box, end_spinner) to pass through to generate_images
    and to report the final outcome once it returns."""
    status_box = st.empty()
    spinner = st.spinner("Submitting task...")
    spinner.__enter__()
    spinner_active = True

    def end_spinner():
        nonlocal spinner_active
        if spinner_active:
            spinner.__exit__(None, None, None)
            spinner_active = False

    def on_task_created(tid):
        end_spinner()
        status_box.info(f"Task created: {tid}. Waiting for result...")

    def on_status(status):
        status_box.info(f"Task status: {status}")

    return on_task_created, on_status, status_box, end_spinner


def run_generation(prompt, images_bytes_list, resolution, aspect_ratio, n, file_prefix):
    api_key = get_api_key()
    if not api_key:
        st.error("No KLING_API_KEY found. Set it in the sidebar.")
        return

    on_task_created, on_status, status_box, end_spinner = _spinner_status_callbacks()
    try:
        images, saved_paths, tid = generate_images(
            api_key, prompt, images_bytes_list, resolution, aspect_ratio, n, file_prefix,
            on_task_created=on_task_created, on_status=on_status,
        )
        status_box.success(f"Done! Task {tid}")
        cols = st.columns(len(images)) if len(images) > 1 else [st]
        for col, img_bytes, path in zip(cols, images, saved_paths):
            col.image(img_bytes, use_container_width=True)
            with open(path, "rb") as f:
                col.download_button("Download", f.read(), file_name=os.path.basename(path), mime="image/png", key=path)
    except Exception as e:
        end_spinner()
        status_box.error(f"Failed: {e}")


def run_generation_to_variations(
    prompt, images_bytes_list, resolution, aspect_ratio, n, file_prefix, state_prefix, references=None,
):
    """Same submit/poll/download/save pipeline as run_generation, but on success stores the
    results as a variation picker (`{state_prefix}_variations`) and advances the tab to the
    'variations' phase, instead of rendering a flat result grid.

    `references` (if given) is the list of {index, kind, description, placement, bytes} for
    the original jewellery reference photos, snapshotted into `{state_prefix}_references` so
    later chat turns can consider reattaching them."""
    api_key = get_api_key()
    if not api_key:
        st.error("No KLING_API_KEY found. Set it in the sidebar.")
        return

    on_task_created, on_status, status_box, end_spinner = _spinner_status_callbacks()
    try:
        images, saved_paths, tid = generate_images(
            api_key, prompt, images_bytes_list, resolution, aspect_ratio, n, file_prefix,
            on_task_created=on_task_created, on_status=on_status,
        )
    except Exception as e:
        end_spinner()
        status_box.error(f"Failed: {e}")
        return

    status_box.success(f"Done! Task {tid}")
    st.session_state[f"{state_prefix}_variations"] = [
        {"bytes": b, "path": p} for b, p in zip(images, saved_paths)
    ]
    st.session_state[f"{state_prefix}_references"] = references or []
    st.session_state[f"{state_prefix}_phase"] = "variations"
    st.rerun()


def reset_conversation(state_prefix):
    """Clear all picker/conversation state (and the upload form's own widget state) for
    this tab, back to the empty upload form with no stale widget state."""
    for key in list(st.session_state.keys()):
        if key.startswith(state_prefix + "_"):
            del st.session_state[key]


def render_variations_picker(state_prefix):
    """Show every variation produced by the initial generation with a 'Continue this one'
    action per image. Picking one seeds the chat phase with that image as the current state."""
    variations = st.session_state.get(f"{state_prefix}_variations", [])
    st.success("Generation complete — pick a variation to continue refining.")
    cols = st.columns(len(variations)) if len(variations) > 1 else [st]
    for i, (col, var) in enumerate(zip(cols, variations)):
        col.image(var["bytes"], use_container_width=True)
        if col.button("Continue this one", key=f"{state_prefix}_pick_{i}", type="primary"):
            st.session_state[f"{state_prefix}_current_image"] = var["bytes"]
            st.session_state[f"{state_prefix}_chat_turns"] = [{"role": "image", "bytes": var["bytes"]}]
            st.session_state[f"{state_prefix}_phase"] = "chat"
            del st.session_state[f"{state_prefix}_variations"]
            st.rerun()

    if st.button("Start over", key=f"{state_prefix}_start_over_variations"):
        reset_conversation(state_prefix)
        st.rerun()


def _decide_turn_references(instruction, references):
    """Run the reattachment decision step for one chat turn. Returns (selected_indices, note).
    Falls back to no reattachment (with an explanatory note) if there are no references to
    consider, no Anthropic key configured, or the decision call fails."""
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


def render_chat_view(state_prefix, resolution, aspect_ratio, file_prefix):
    """Multi-turn conversational refinement of the current image. Each turn is checked against
    the original jewellery references and edits either just the latest image, or the latest
    image plus whichever reference photo(s) that turn's instruction implies; it always produces
    exactly one result, which becomes the new current image and is appended to the visible
    thread alongside a short note on what was used."""
    for turn in st.session_state.get(f"{state_prefix}_chat_turns", []):
        if turn["role"] == "image":
            st.image(turn["bytes"], width=350)
        elif turn["role"] == "user":
            with st.chat_message("user"):
                st.write(turn["text"])
        elif turn["role"] == "assistant":
            with st.chat_message("assistant"):
                if turn.get("note"):
                    st.caption(turn["note"])
                st.image(turn["bytes"], use_container_width=True)

    instruction = st.chat_input("Describe the next change...", key=f"{state_prefix}_chat_input")
    if instruction:
        api_key = get_api_key()
        if not api_key:
            st.error("No KLING_API_KEY found. Set it in the sidebar.")
        else:
            current_bytes = st.session_state[f"{state_prefix}_current_image"]
            references = st.session_state.get(f"{state_prefix}_references", [])
            selected_indices, note = _decide_turn_references(instruction, references)
            prompt, images_bytes_list = build_turn_context(
                instruction, references, selected_indices, current_bytes,
            )
            on_task_created, on_status, status_box, end_spinner = _spinner_status_callbacks()
            try:
                images, saved_paths, tid = generate_images(
                    api_key, prompt, images_bytes_list, resolution, aspect_ratio, 1, file_prefix,
                    on_task_created=on_task_created, on_status=on_status,
                )
            except Exception as e:
                end_spinner()
                status_box.error(f"Failed: {e}")
            else:
                status_box.empty()
                new_bytes = images[0]
                turns = st.session_state[f"{state_prefix}_chat_turns"]
                turns.append({"role": "user", "text": instruction})
                turns.append({"role": "assistant", "bytes": new_bytes, "note": note})
                st.session_state[f"{state_prefix}_current_image"] = new_bytes
                st.rerun()

    if st.button("Start over", key=f"{state_prefix}_start_over_chat"):
        reset_conversation(state_prefix)
        st.rerun()
