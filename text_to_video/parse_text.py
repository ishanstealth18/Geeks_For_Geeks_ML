import base64
import re
import numpy as np
import pymupdf
import requests
from google.genai import types
import streamlit as st
from google import genai
from pydantic import BaseModel
import json
import os

import transformers.utils.import_utils as import_utils

if not hasattr(import_utils, "is_torch_fx_available"):
    import_utils.is_torch_fx_available = lambda: True

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"], http_options={"api_version": "v1beta"})

CF_ACCOUNT_ID = st.secrets["CF_ACCOUNT_ID"]
CF_API_TOKEN = st.secrets["CF_API_TOKEN"]


class Scene(BaseModel):
    narration: str
    visual_prompt: str


class Storyboard(BaseModel):
    title: str
    scenes: list[Scene]


def parse_text(text_input):
    doc = pymupdf.open(stream=text_input, filetype="pdf")  # open a document
    out = open("output.txt", "wb")  # create a text output
    for page in doc:  # iterate the document pages
        text = page.get_text().encode("utf8")  # get plain text (is in UTF-8)
        out.write(text)  # write text of page
        out.write(bytes((12,)))  # write page delimiter (form feed 0x0C)
    out.close()
    doc.close()

    return out


def generate_summary():
    input_file = "output.txt"
    uploaded_file = client.files.upload(file=input_file)
    prompt = (f"As a teacher I want to have a brief summary from the attached file with maximum 2 points in text "
              f"format. The text shall be used for creating animations. The concept is related to physics.")
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[uploaded_file, prompt],
        config=types.GenerateContentConfig(
            temperature=0.2,  # Low temperature keeps the summary factual and focused
        )
    )
    print(response.text)
    return response.text


API_BASE_URL = "https://api.cloudflare.com/client/v4/accounts/004ed5d90ccdd88e7bc745045dfae1c9/ai/run/"
headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}


def run(model, inputs):
    input = { "messages": inputs }
    response = requests.post(f"{API_BASE_URL}{model}", headers=headers, json=input)
    return response.json()


def generate_storyboard(input_txt):
    print("Creating Storyboard...")

    system_prompt = """
       You are an educational video storyboard creator for physics concepts. Convert the provided summary into a 3-scene storyboard. 
       Return ONLY valid JSON with this exact schema:
       {
         "title": "Short engaging title",
         "scenes": [
           {
             "narration": "Clear, friendly spoken voiceover for this scene (1-2 sentences).",
             "visual_prompt": "Detailed static 2D vector educational diagram description for an AI image generator. Use
             alternate word for "erect" like "upright". Do not use any adult or vulgar words.
           }
         ]
       }
       """

    payload = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Create a storyboard from this summary:\n\n{input_txt}"}
    ]

    output = run("@cf/google/gemma-4-26b-a4b-it", payload)
    print("RAW OUTPUT:", output)
    # 1. Extract the text string from Cloudflare's response structure
    if isinstance(output, dict):
        result = output.get("result", output)
        if "choices" in result:
            raw_text = result["choices"][0]["message"]["content"]
        elif "response" in result:
            raw_text = result["response"]
        else:
            return result  # Already parsed dictionary
    else:
        raw_text = output

    # 2. Strip ```json ... ``` fences if present and parse into a Python dict
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
    print(cleaned)
    return json.loads(cleaned)


def generate_scene_image(scene, index):
    print("Creating images...")
    # Frame the prompt as a clear static educational diagram
    clean_visual = re.sub(r"[\\`*_{}\[\]#$]", "", scene["visual_prompt"]).strip()
    prompt = (
        f"Clean, high-contrast educational physics diagram, 16:9 widescreen, "
        f"sharp labels: {clean_visual}"
    )

    filepath = os.path.join(os.getcwd(), f"scene_{index + 1}.png")
    if os.path.exists(filepath):
        return filepath

    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/leonardo/phoenix-1.0"
    headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}
    payload = { "prompt": prompt,
        "negative_prompt": "blurry text, misspelled words, 3d render, messy sketch, watermark, cluttered",
        "width": 1280,
        "height": 720,
        "num_steps": 25,}

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()

    # Cloudflare returns base64-encoded image data inside result.image
    content_type = response.headers.get("Content-Type", "")
    if "application/json" in content_type:
        image_b64 = response.json()["result"]["image"]
        image_bytes = base64.b64decode(image_b64)
    else:
        image_bytes = response.content

    with open(filepath, "wb") as f:
        f.write(image_bytes)

    print(f"Saved: {filepath}")
    return filepath


def get_cf_embedding(text):

    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/baai/bge-base-en-v1.5"
    res = requests.post(
        url,
        headers={"Authorization": f"Bearer {CF_API_TOKEN}"},
        json={"text": [text]},
        timeout=30,
    )
    res.raise_for_status()
    return np.array(res.json()["result"]["data"][0])