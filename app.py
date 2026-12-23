"""False News Detector: paste an article, see which kind of news it is written like."""
import json

import streamlit as st

from newscheck.model import FOLDER, NewsChecker

st.set_page_config(page_title="False News Detector", page_icon="📰")

MAX_CHARS = 20_000


@st.cache_resource
def checker():
    return NewsChecker()


@st.cache_data
def results():
    return json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))


def answer(score):
    if score >= 0.8:
        return st.error, "Written like the fake news it learned from"
    if score <= 0.2:
        return st.success, "Written like the real news it learned from"
    return st.warning, "Not sure"


st.title("False News Detector")
st.write("Paste an English news article. A small neural network compares how it is written with "
         "thousands of real and fake articles.")

with st.form("check"):
    text = st.text_area("Article text", height=240, max_chars=MAX_CHARS,
                        placeholder="Paste the headline and the article here")
    go = st.form_submit_button("Check article", type="primary")

if go:
    score = checker().fake_score(text)
    if score is None:
        st.warning("Paste a longer piece of English text. A few sentences work best.")
    else:
        box, message = answer(score)
        box(f"**{message}**")
        st.progress(score, f"Fake score: {score:.0%}")

st.info("This checks writing style, not facts. A true story can get a high score and a false one can get "
        "a low score. Always check the source.")

with st.expander("How well does it work?"):
    r = results()
    full, title = r["full_article"], r["headline_only"]
    st.write(f"On {full['articles']:,} test articles it had not seen, it was right "
             f"{full['accuracy']:.1%} of the time. On headlines alone it was right {title['accuracy']:.1%} of the time.")
    st.write("The test articles come from the same collection as the training articles, mostly US political news "
             "from about 2015 to 2018. Expect it to do worse on newer news, other topics and news from India.")
