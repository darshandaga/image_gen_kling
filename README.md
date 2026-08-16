# Jewellery Image Studio

A Streamlit app for generating and editing jewellery-on-model images using the Kling AI Image O1 (omni-image) API, with Claude vision used to auto-detect jewellery type/description from reference photos.

## Features

- **Jewellery -> New Indian Model** — upload jewellery reference photos and generate a new AI model wearing them.
- **Jewellery -> Your Model Photo** — apply jewellery to a specific model photo you provide, keeping the model unchanged.
- **Edit an Image** — apply a free-text edit instruction to an existing image.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root with:

```
KLING_API_KEY=your_kling_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

## Run

```bash
streamlit run app.py
```

## Project structure

```
app.py                    # Streamlit entrypoint
src/
  prompts.py               # prompt-building logic
  kling_core.py             # Kling API client
  jewellery_vision.py       # Claude vision helper
  ui_components.py          # Streamlit widgets + generation orchestration
```
