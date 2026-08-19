"""Streamlit UI for generating and editing jewellery-on-model images via Kling AI Image O1."""
import streamlit as st

from src import intent
from src.prompts import (
    build_edit_prompt,
    build_existing_model_prompt,
    build_item_summary,
    build_new_model_prompt,
    build_turn_context,
    is_skip_phrase,
)
from src.ui_components import (
    analyze_jewellery_images,
    decide_turn_references,
    generate_images,
    get_anthropic_key,
    get_api_key,
)

st.set_page_config(page_title="Jewellery Image Studio", layout="wide")

EMPTY_STATE_HINT = (
    "Tell me what you'd like to do — put your jewellery on a newly generated model, "
    "or put it on a model photo you provide. You can attach images together with your message. "
    "Or attach a single photo with an edit instruction to tweak it directly."
)
GREETING_AND_MENU = (
    "Hi! I can help you put your jewellery on a model. What would you like to do?\n\n"
    "1. Put it on a brand-new, generated Indian model\n"
    "2. Put it on a model photo you provide\n\n"
    "Just tell me which one, in your own words — no need to type the number."
)
UNCLEAR_REPLY = "Sorry, I didn't catch which one you meant.\n\n" + GREETING_AND_MENU
ASK_FOR_JEWELLERY = "Great — attach one or more jewellery photos (necklace, earrings, bangles, etc.) to get started."
ASK_FOR_JEWELLERY_AND_MODEL = (
    "Great — attach your jewellery photos (necklace, earrings, bangles, etc.) together with a "
    "photo of the model who'll wear them, all in one message."
)
NOT_ENOUGH_PHOTOS = (
    "I need at least one jewellery photo and one model photo, attached together — "
    "please attach both (2 or more images)."
)
ASK_MODEL_LOOK = (
    "Got it. Do you have a specific look in mind for the model — outfit, pose, setting? "
    "Reply with a description, or say \"skip\" / \"surprise me\" to let me decide."
)
ASK_FREEFORM_INSTRUCTION = "Got your photo — what would you like changed about it?"
NEW_PHOTO_MID_REFINEMENT = (
    "I can only keep editing the current image in this conversation — attach a new photo by "
    "starting a new conversation instead."
)
NO_API_KEY_ERROR = "No KLING_API_KEY found. Set it in the sidebar."


def ask_model_photo_id(n):
    return (
        f"Got {n} images. Which one is the model photo — the person who'll be wearing the "
        f"jewellery? Reply with its number (1-{n})."
    )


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

        st.divider()
        if st.button("New conversation", use_container_width=True):
            st.session_state["conversation"] = []
            st.session_state["flow"] = {"stage": "start"}
            st.rerun()
    return resolution, aspect_ratio, n_variations


def get_flow():
    return st.session_state.setdefault("flow", {"stage": "start"})


def say(text=None, images=None, turn_type=None):
    conversation = st.session_state.setdefault("conversation", [])
    turn = {"role": "assistant", "text": text}
    if images:
        turn["images"] = images
    if turn_type:
        turn["type"] = turn_type
    conversation.append(turn)


def render_message(idx, turn, conversation_len):
    with st.chat_message(turn["role"]):
        if turn.get("text"):
            st.write(turn["text"])
        images = turn.get("images") or []
        if not images:
            return
        if turn.get("type") == "variations":
            flow = get_flow()
            is_pending = flow.get("stage") == "await_variation_pick" and idx == conversation_len - 1
            cols = st.columns(len(images)) if len(images) > 1 else [st]
            for i, (col, img_bytes) in enumerate(zip(cols, images)):
                col.image(img_bytes, use_container_width=True)
                if is_pending and col.button("Pick this one", key=f"pick_{idx}_{i}", type="primary"):
                    pick_variation(i)
        else:
            cols = st.columns(len(images)) if len(images) > 1 else [st]
            for col, img_bytes in zip(cols, images):
                col.image(img_bytes, use_container_width=True)


def render_conversation():
    conversation = st.session_state.setdefault("conversation", [])
    if not conversation:
        st.info(EMPTY_STATE_HINT)
        return
    for idx, turn in enumerate(conversation):
        render_message(idx, turn, len(conversation))


def pick_variation(i):
    flow = get_flow()
    image_bytes, _path = flow["variations"][i]
    flow["current_image"] = image_bytes
    flow["stage"] = "refine_chat"
    say(f"Picked variation {i + 1}. Describe any changes you'd like, or you're done here.")
    st.rerun()


def run_item_detection(attachments):
    """Run auto-detection on newly attached jewellery photos and post the confirm-or-correct
    summary. Shared by both flows — for flow 2 this only ever sees the images left over after
    the model photo has been identified and set aside."""
    flow = get_flow()
    items, any_failed = analyze_jewellery_images(attachments)
    flow["items"] = items
    flow["stage"] = "await_confirmation"
    summary = build_item_summary(items)
    if any_failed:
        summary += "\n\n(Auto-detect wasn't available for at least one image — double check the types above.)"
    say(summary)


def present_variations(images, saved_paths):
    """Shared tail of both flows' generation step: stash the results for picking and post the
    variation-picker message."""
    flow = get_flow()
    flow["variations"] = list(zip(images, saved_paths))
    flow["references"] = flow.get("items", [])
    flow["stage"] = "await_variation_pick"
    count = len(images)
    say(
        f"Here {'is' if count == 1 else 'are'} {count} variation{'s' if count != 1 else ''} "
        "— pick one to continue refining.",
        images=images, turn_type="variations",
    )


def classify_flow_choice(text):
    if not text:
        return "unclear"
    anthropic_key = get_anthropic_key()
    if not anthropic_key:
        return "unclear"
    try:
        return intent.classify_flow_intent(text, api_key=anthropic_key)
    except Exception:
        return "unclear"


def classify_model_photo_choice(text, n):
    if not text:
        return None
    anthropic_key = get_anthropic_key()
    if not anthropic_key:
        return None
    try:
        return intent.classify_model_photo_index(text, n, api_key=anthropic_key)
    except Exception:
        return None


def classify_variation_choice(text, n):
    if not text:
        return None
    anthropic_key = get_anthropic_key()
    if not anthropic_key:
        return None
    try:
        return intent.classify_variation_pick(text, n, api_key=anthropic_key)
    except Exception:
        return None


def route_flow_choice(flow, choice, attachments):
    is_first_message = flow["stage"] == "start"
    if choice == "flow1":
        flow["kind"] = "flow1"
        flow["stage"] = "flow1_await_jewellery"
        if attachments:
            run_item_detection(attachments)
        else:
            say(ASK_FOR_JEWELLERY)
    elif choice == "flow2":
        flow["kind"] = "flow2"
        flow["stage"] = "flow2_await_photos"
        if attachments:
            handle_flow2_photos(attachments)
        else:
            say(ASK_FOR_JEWELLERY_AND_MODEL)
    else:
        say(GREETING_AND_MENU if is_first_message else UNCLEAR_REPLY)
        flow["stage"] = "await_menu_reply"


def handle_flow2_photos(attachments):
    flow = get_flow()
    if len(attachments) < 2:
        say(NOT_ENOUGH_PHOTOS)
        return
    flow["pending_images"] = attachments
    flow["stage"] = "flow2_await_model_id"
    say(ask_model_photo_id(len(attachments)))


def handle_flow2_model_id(text):
    flow = get_flow()
    pending = flow.get("pending_images", [])
    idx = classify_model_photo_choice(text, len(pending))
    if idx is None:
        say("Sorry, I didn't catch which image is the model photo.\n\n" + ask_model_photo_id(len(pending)))
        return

    flow["model_bytes"] = pending[idx - 1]["bytes"]
    jewellery_attachments = pending[:idx - 1] + pending[idx:]
    flow.pop("pending_images", None)
    run_item_detection(jewellery_attachments)


def handle_confirmation(text, resolution, aspect_ratio, n_variations):
    flow = get_flow()
    items = flow["items"]
    anthropic_key = get_anthropic_key()
    try:
        result = intent.classify_item_confirmation(text, items, api_key=anthropic_key)
    except Exception as e:
        say(f"Sorry, I couldn't process that ({e}). Please try again.\n\n" + build_item_summary(items))
        return

    corrections = intent.filter_valid_corrections(result["corrections"], len(items))
    if corrections:
        flow["items"] = intent.apply_corrections(items, corrections)
        say(build_item_summary(flow["items"]))
        return
    if result["confirmed"]:
        if flow["kind"] == "flow1":
            flow["stage"] = "flow1_await_model_look"
            say(ASK_MODEL_LOOK)
        else:
            run_flow2_generation(resolution, aspect_ratio, n_variations)
        return
    say("Sorry, I didn't quite catch that.\n\n" + build_item_summary(items))


def run_flow1_generation(model_desc, resolution, aspect_ratio, n_variations):
    flow = get_flow()
    api_key = get_api_key()
    if not api_key:
        say(NO_API_KEY_ERROR)
        return

    items = flow["items"]
    prompt = build_new_model_prompt(items, model_desc)
    images_bytes_list = [it["bytes"] for it in items]
    with st.spinner("Generating..."):
        try:
            images, saved_paths, _tid = generate_images(
                api_key, prompt, images_bytes_list, resolution, aspect_ratio,
                n_variations, "flow1_new_model",
            )
        except Exception as e:
            say(f"Generation failed: {e}")
            return

    present_variations(images, saved_paths)


def run_flow2_generation(resolution, aspect_ratio, n_variations):
    flow = get_flow()
    api_key = get_api_key()
    if not api_key:
        say(NO_API_KEY_ERROR)
        return

    items = flow["items"]
    model_index = len(items) + 1
    prompt = build_existing_model_prompt(items, model_index)
    images_bytes_list = [it["bytes"] for it in items] + [flow["model_bytes"]]
    with st.spinner("Generating..."):
        try:
            images, saved_paths, _tid = generate_images(
                api_key, prompt, images_bytes_list, resolution, aspect_ratio,
                n_variations, "flow2_existing_model",
            )
        except Exception as e:
            say(f"Generation failed: {e}")
            return

    present_variations(images, saved_paths)


def run_freeform_generation(instruction, resolution, aspect_ratio, n_variations):
    flow = get_flow()
    api_key = get_api_key()
    if not api_key:
        say(NO_API_KEY_ERROR)
        return

    prompt = build_edit_prompt(instruction)
    with st.spinner("Generating..."):
        try:
            images, saved_paths, _tid = generate_images(
                api_key, prompt, [flow["source_image"]], resolution, aspect_ratio,
                n_variations, "freeform_edit",
            )
        except Exception as e:
            say(f"Generation failed: {e}")
            return

    present_variations(images, saved_paths)


def run_refinement(instruction, resolution, aspect_ratio):
    flow = get_flow()
    api_key = get_api_key()
    if not api_key:
        say(NO_API_KEY_ERROR)
        return

    references = flow.get("references", [])
    selected_indices, note = decide_turn_references(instruction, references)
    prompt, images_bytes_list = build_turn_context(
        instruction, references, selected_indices, flow["current_image"],
    )
    with st.spinner("Generating..."):
        try:
            images, _saved_paths, _tid = generate_images(
                api_key, prompt, images_bytes_list, resolution, aspect_ratio, 1,
                f"{flow.get('kind', 'refine')}_refine",
            )
        except Exception as e:
            say(f"Generation failed: {e}")
            return

    flow["current_image"] = images[0]
    say(note, images=images)


def handle_submission(user_input, resolution, aspect_ratio, n_variations):
    conversation = st.session_state.setdefault("conversation", [])
    flow = get_flow()
    text = (user_input.text or "").strip()
    files = user_input.files or []
    images = [f.getvalue() for f in files]
    conversation.append({"role": "user", "text": text, "images": images})
    attachments = [{"name": f.name, "bytes": b} for f, b in zip(files, images)]

    stage = flow["stage"]
    if stage == "start" and len(attachments) == 1:
        flow["kind"] = "freeform"
        flow["source_image"] = attachments[0]["bytes"]
        if text:
            run_freeform_generation(text, resolution, aspect_ratio, n_variations)
        else:
            flow["stage"] = "freeform_await_instruction"
            say(ASK_FREEFORM_INSTRUCTION)
    elif stage in ("start", "await_menu_reply"):
        route_flow_choice(flow, classify_flow_choice(text), attachments)
    elif stage == "freeform_await_instruction":
        if not text:
            say(ASK_FREEFORM_INSTRUCTION)
        else:
            run_freeform_generation(text, resolution, aspect_ratio, n_variations)
    elif stage == "flow1_await_jewellery":
        if attachments:
            run_item_detection(attachments)
        else:
            say(ASK_FOR_JEWELLERY)
    elif stage == "flow2_await_photos":
        if attachments:
            handle_flow2_photos(attachments)
        else:
            say(ASK_FOR_JEWELLERY_AND_MODEL)
    elif stage == "flow2_await_model_id":
        handle_flow2_model_id(text)
    elif stage == "await_confirmation":
        handle_confirmation(text, resolution, aspect_ratio, n_variations)
    elif stage == "flow1_await_model_look":
        model_desc = "" if (not text or is_skip_phrase(text)) else text
        run_flow1_generation(model_desc, resolution, aspect_ratio, n_variations)
    elif stage == "await_variation_pick":
        n = len(flow.get("variations", []))
        idx = classify_variation_choice(text, n) if n else None
        if idx is not None:
            pick_variation(idx - 1)
        else:
            say("Pick one of the variations above to continue, or start a new conversation.")
    elif stage == "refine_chat":
        if attachments:
            say(NEW_PHOTO_MID_REFINEMENT)
        elif not text:
            say("Tell me what you'd like to change.")
        else:
            run_refinement(text, resolution, aspect_ratio)
    else:
        say("Something went wrong — please start a new conversation.")


def main():
    resolution, aspect_ratio, n_variations = render_sidebar()

    st.title("Jewellery Image Studio")

    render_conversation()

    user_input = st.chat_input(
        "Type a message or attach jewellery/model photos...",
        accept_file="multiple",
        file_type=["png", "jpg", "jpeg", "webp"],
    )
    if user_input:
        handle_submission(user_input, resolution, aspect_ratio, n_variations)
        st.rerun()


if __name__ == "__main__":
    main()
