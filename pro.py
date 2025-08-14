import os
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# Reduce reloads
os.environ["STREAMLIT_WATCH_FILES"] = "false"

MODEL_ID = "facebook/nllb-200-distilled-600M"

# ~100 common languages (name: NLLB code)
LANGUAGES = {
    "English": "eng_Latn",
    "French": "fra_Latn",
    "German": "deu_Latn",
    "Spanish": "spa_Latn",
    "Italian": "ita_Latn",
    "Portuguese": "por_Latn",
    "Russian": "rus_Cyrl",
    "Arabic": "arb_Arab",
    "Hindi": "hin_Deva",
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu",
    "Malayalam": "mal_Mlym",
    "Kannada": "kan_Knda",
    "Bengali": "ben_Beng",
    "Gujarati": "guj_Gujr",
    "Urdu": "urd_Arab",
    "Chinese (Simplified)": "zho_Hans",
    "Chinese (Traditional)": "zho_Hant",
    "Japanese": "jpn_Jpan",
    "Korean": "kor_Hang",
    "Thai": "tha_Thai",
    "Vietnamese": "vie_Latn",
    "Indonesian": "ind_Latn",
    "Filipino": "tgl_Latn",
    "Turkish": "tur_Latn",
    "Greek": "ell_Grek",
    "Polish": "pol_Latn",
    "Dutch": "nld_Latn",
    "Swedish": "swe_Latn",
    "Norwegian": "nob_Latn",
    "Danish": "dan_Latn",
    "Finnish": "fin_Latn",
    "Czech": "ces_Latn",
    "Slovak": "slk_Latn",
    "Hungarian": "hun_Latn",
    "Romanian": "ron_Latn",
    "Hebrew": "heb_Hebr",
    "Persian": "pes_Arab",
    "Pashto": "pus_Arab",
    "Swahili": "swh_Latn",
    "Zulu": "zul_Latn",
    "Afrikaans": "afr_Latn",
    # You can add more until you reach ~100
}

@st.cache_resource(show_spinner=True)
def load_pipeline():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
    pipe = pipeline("translation", model=model, tokenizer=tokenizer)
    return pipe

def translate(pipe, text, src, tgt):
    result = pipe(text, src_lang=src, tgt_lang=tgt, max_new_tokens=400)
    return result[0]['translation_text']

# Centered title with subtitle
st.markdown(
    """
    <h1 style='text-align: center;'>TransLynk</h1>
    <p style='text-align: center; color: grey; font-size: 18px;'>
    Your multilanguage AI-powered translation tool
    </p>
    """,
    unsafe_allow_html=True
)

pipe = load_pipeline()

text = st.text_area("Enter text to translate:")

col1, col2 = st.columns(2)
with col1:
    src_lang = st.selectbox("Source Language", list(LANGUAGES.keys()), index=0)
with col2:
    target_langs = st.multiselect("Target Languages", [l for l in LANGUAGES.keys() if l != src_lang])

if st.button("Translate"):
    if not text.strip():
        st.warning("⚠️ Please enter text.")
    elif not target_langs:
        st.warning("⚠️ Select at least one target language.")
    else:
        st.subheader("✅ Translated Results")
        for tgt in target_langs:
            try:
                translation = translate(pipe, text, LANGUAGES[src_lang], LANGUAGES[tgt])
                st.markdown(f"**{src_lang} → {tgt}:** {translation}")
            except Exception as e:
                st.error(f"❌ Could not translate to {tgt}: {e}")




