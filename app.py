import json
import tempfile
import time

import streamlit as st
from PIL import Image

from predict import predict

# Configure the Streamlit application.
st.set_page_config(
    page_title="DocMind AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling for the application interface.
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.block-container{
    padding-top:2rem;
}

.card{
    background:#1E222B;
    padding:20px;
    border-radius:15px;
    border:1px solid #30363d;
}

.metric-card{
    background:#161B22;
    padding:15px;
    border-radius:12px;
    text-align:center;
}

.big-title{
    font-size:42px;
    font-weight:700;
    color:white;
}

.subtitle{
    color:#9aa4b2;
    font-size:18px;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:50px;
}

</style>
""", unsafe_allow_html=True)

# Project title and description.
st.markdown('<div class="big-title">DocMind AI</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">Vision Language Model for Intelligent Document Understanding</div>',
    unsafe_allow_html=True,
)

st.divider()


# Upload a receipt image for information extraction.
uploaded = st.file_uploader(
    "Upload Receipt",
    type=["jpg", "jpeg", "png"]
)

if uploaded:

    image = Image.open(uploaded)

    # Save the uploaded image temporarily so it can be processed
    # by the prediction pipeline.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as f:

        image.save(f.name)

        image_path = f.name

    left, right = st.columns([1,1])

    with left:

        st.image(image, use_container_width=True)

    with right:

        # Trigger the complete OCR and extraction pipeline.
        if st.button("Extract Information", use_container_width=True):

            start=time.time()

            with st.spinner("Running AI Pipeline..."):

                result=predict(image_path)

            end=time.time()

            st.success("Extraction Complete")

            # Display basic inference statistics.
            a,b,c=st.columns(3)

            a.metric(
                "Processing Time",
                f"{end-start:.2f}s"
            )

            b.metric(
                "Fields",
                len(result)
            )

            c.metric(
                "Model",
                "LayoutLMv3"
            )

            st.divider()

            st.subheader("Extracted Information")

            st.write("### Company")
            st.success(result.get("company","Not Found"))

            st.write("### Date")
            st.info(result.get("date","Not Found"))

            st.write("### Total")
            st.success(result.get("total","Not Found"))

            st.write("### Address")
            st.text_area(
                "",
                result.get("address","Not Found"),
                height=130
            )

            # Export the extracted information as a JSON file.
            st.download_button(
                "⬇ Download JSON",
                json.dumps(result,indent=4),
                "result.json",
                "application/json"
            )

st.divider()

# Footer displaying the core technologies used in the project.
st.markdown(
"""
<div class="footer">

Built using

LayoutLMv3 • EasyOCR • PyTorch • Hugging Face Transformers • Streamlit

</div>
""",
unsafe_allow_html=True
)