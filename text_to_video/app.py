import asyncio
import time
import numpy as np
import streamlit as st
import parse_text
from rapidfuzz import fuzz


def generate_image(scenes):
    saved_files = []
    for i, scene in enumerate(scenes):
        filepath = parse_text.generate_scene_image(scene, i)
        if filepath:
            saved_files.append(filepath)

        # Wait 10 seconds between scenes to avoid hitting RPM limits
        if i < len(scenes) - 1:
            time.sleep(10)
    return saved_files


def main():
    st.title("Text To Video Converter")

    text_input = st.file_uploader(label="Upload Text files:", type='pdf')

    if st.button("Submit"):
        if text_input is not None:
            pdf_bytes = text_input.getvalue()
            parse_text.parse_text(pdf_bytes)
            summary_txt = parse_text.generate_summary()
            with st.spinner("Creating Storyboard..."):
                story_board = parse_text.generate_storyboard(summary_txt)
            with st.spinner("Generating images..."):
                generate_image(story_board["scenes"])
            st.success("All scenes generation completed!!")

            # evaluate
            generated_script = " ".join(scene["narration"] for scene in story_board["scenes"])
            lexical_score = fuzz.token_set_ratio(summary_txt, generated_script) / 100.0

            # 2. Semantic cosine similarity (fast replacement for BERTScore, uses ~2 Neurons)
            emb_src = parse_text.get_cf_embedding(summary_txt)
            emb_gen = parse_text.get_cf_embedding(generated_script)
            semantic_score = np.dot(emb_src, emb_gen) / (np.linalg.norm(emb_src) * np.linalg.norm(emb_gen))

            st.write("Lexical Score: ", lexical_score)
            st.write("Semantic Score: ", semantic_score)



if __name__ == "__main__":
    main()

