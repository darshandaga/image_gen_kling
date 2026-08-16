"""Shared helpers for calling the Kling AI Image O1 omni-image endpoint."""
import base64
import json
import os
import time
import urllib.request
import urllib.error

BASE_URL = "https://api-singapore.klingai.com"
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(PROJECT_DIR, ".env")


def load_api_key():
    with open(ENV_PATH) as f:
        for line in f:
            line = line.strip()
            if line.startswith("KLING_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("KLING_API_KEY not found in .env")


def _api_request(method, path, api_key, body=None):
    url = BASE_URL + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} calling {path}: {err_body}") from None


def submit_omni_image(api_key, prompt, image_bytes_list, resolution="2k", aspect_ratio="3:4", n=1):
    image_list = [{"image": base64.b64encode(b).decode("utf-8")} for b in image_bytes_list]
    body = {
        "model_name": "kling-image-o1",
        "prompt": prompt,
        "image_list": image_list,
        "resolution": resolution,
        "n": n,
        "aspect_ratio": aspect_ratio,
    }
    resp = _api_request("POST", "/v1/images/omni-image", api_key, body)
    if resp.get("code") not in (0, None):
        raise RuntimeError(json.dumps(resp, indent=2))
    return resp["data"]["task_id"]


def poll_task(api_key, task_id, on_status=None, interval=5, timeout=600):
    start = time.time()
    while True:
        time.sleep(interval)
        status_resp = _api_request("GET", f"/v1/images/omni-image/{task_id}", api_key)
        data = status_resp.get("data", {})
        status = data.get("task_status")
        if on_status:
            on_status(status)
        if status == "succeed":
            return [img["url"] for img in data.get("task_result", {}).get("images", [])]
        if status == "failed":
            raise RuntimeError(data.get("task_status_msg") or "Task failed")
        if time.time() - start > timeout:
            raise TimeoutError("Task polling timed out")


def download_image(url):
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def generate(api_key, prompt, image_bytes_list, resolution="2k", aspect_ratio="3:4", n=1, on_status=None):
    task_id = submit_omni_image(api_key, prompt, image_bytes_list, resolution, aspect_ratio, n)
    urls = poll_task(api_key, task_id, on_status=on_status)
    return [download_image(u) for u in urls], task_id
