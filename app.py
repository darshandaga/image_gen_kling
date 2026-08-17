"""Streamlit UI for generating and editing jewellery-on-model images via Kling AI Image O1."""
import streamlit as st

from src.prompts import build_edit_prompt, build_existing_model_prompt, build_new_model_prompt
from src.ui_components import (
    get_api_key,
    jewellery_item_inputs,
    prompt_override_box,
    render_chat_view,
    render_variations_picker,
    run_generation,
    run_generation_to_variations,
)

st.set_page_config(page_title="Jewellery Image Studio", layout="wide")


def render_sidebar():
    with st.sidebar:
        st.header("Settings")
        key_input = st.text_input("KLING_API_KEY", value=get_api_key(), type="password")
        st.session_state["api_key"] = key_input
        resolution = st.selectbox("Resolution", ["1k", "2k"], index=1)
        aspect_ratio = st.selectbox(
            "Aspect ratio",
            ["3:4", "1:1", "4:3", "16:9", "9:16", "2:3", "3:2"],
            index=0,
        )
        n_variations = st.slider("Number of variations", 1, 4, 1)
    return resolution, aspect_ratio, n_variations


def render_new_model_tab(resolution, aspect_ratio, n_variations):
    """Tab 1: N jewellery images -> generate a new Indian model wearing them, then a
    variation picker, then a conversational chat to keep refining the picked image."""
    st.subheader("Put jewellery on a newly generated Indian model")

    phase = st.session_state.get("t1_phase", "form")
    if phase == "variations":
        render_variations_picker("t1")
        return
    if phase == "chat":
        render_chat_view("t1", resolution, aspect_ratio, "new_model_chat")
        return

    st.caption("Upload any number of jewellery reference photos. Pick a type for each — that's all that's required.")

    files = st.file_uploader(
        "Jewellery images", type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True, key="t1_files",
    )
    if not files:
        st.info("Upload at least one jewellery image to continue.")
        return

    items = jewellery_item_inputs(files, "t1")
    model_desc = st.text_input(
        "Model / scene description (optional)",
        placeholder="e.g. wearing a deep red silk saree, soft curled hair, seated pose",
        key="t1_model_desc",
    )

    prompt = build_new_model_prompt(items, model_desc)
    prompt = prompt_override_box(prompt, repr(items) + model_desc, "t1")

    if st.button("Generate", key="t1_generate", type="primary"):
        images_bytes = [f.getvalue() for f in files]
        references = [
            {**item, "bytes": img_bytes} for item, img_bytes in zip(items, images_bytes)
        ]
        run_generation_to_variations(
            prompt, images_bytes, resolution, aspect_ratio, n_variations, "new_model", "t1",
            references=references,
        )


def render_existing_model_tab(resolution, aspect_ratio, n_variations):
    """Tab 2: Jewellery images + an existing model photo -> put jewellery on that model."""
    st.subheader("Put jewellery on a specific model photo you provide")
    st.caption(
        "Upload one or more jewellery images plus the model photo. The model photo is the last "
        "reference image; the prompt keeps her face/pose/outfit unchanged and only adds the jewellery."
    )

    jewellery_files = st.file_uploader(
        "Jewellery images", type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True, key="t2_jewellery",
    )
    model_file = st.file_uploader(
        "Model photo", type=["png", "jpg", "jpeg", "webp"], key="t2_model",
    )
    if not (jewellery_files and model_file):
        st.info("Upload at least one jewellery image and one model photo to continue.")
        return

    model_index = len(jewellery_files) + 1
    st.image(model_file, caption=f"image_{model_index} (model — kept unchanged)", width=150)
    items = jewellery_item_inputs(jewellery_files, "t2")

    prompt = build_existing_model_prompt(items, model_index)
    prompt = prompt_override_box(prompt, repr(items), "t2")

    if st.button("Generate", key="t2_generate", type="primary"):
        images_bytes = [f.getvalue() for f in jewellery_files] + [model_file.getvalue()]
        run_generation(prompt, images_bytes, resolution, aspect_ratio, n_variations, "model_with_jewellery")


def render_edit_tab(resolution, aspect_ratio, n_variations):
    """Tab 3: Edit an existing image with a free-text instruction."""
    st.subheader("Edit an image with a text instruction")
    st.caption(
        "Upload an image and describe the edit you want (e.g. \"make the image lighter\", "
        "\"change the camera angle to a side profile\", \"remove the background\")."
    )

    edit_file = st.file_uploader("Image to edit", type=["png", "jpg", "jpeg", "webp"], key="t3_file")
    if not edit_file:
        st.info("Upload an image to edit.")
        return

    st.image(edit_file, caption="Source image", width=250)
    instruction = st.text_area(
        "Edit instruction", placeholder="Make the lighting brighter and more even.",
        height=100, key="t3_instruction",
    )

    if st.button("Apply Edit", key="t3_generate", type="primary"):
        if not instruction.strip():
            st.warning("Please describe the edit you want.")
        else:
            prompt = build_edit_prompt(instruction)
            run_generation(prompt, [edit_file.getvalue()], resolution, aspect_ratio, n_variations, "edited")


def main():
    resolution, aspect_ratio, n_variations = render_sidebar()

    st.title("Jewellery Image Studio")

    tab1, tab2, tab3 = st.tabs([
        "1. Jewellery -> New Indian Model",
        "2. Jewellery -> Your Model Photo",
        "3. Edit an Image",
    ])
    with tab1:
        render_new_model_tab(resolution, aspect_ratio, n_variations)
    with tab2:
        render_existing_model_tab(resolution, aspect_ratio, n_variations)
    with tab3:
        render_edit_tab(resolution, aspect_ratio, n_variations)


if __name__ == "__main__":
    main()
