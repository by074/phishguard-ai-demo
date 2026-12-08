"""Streamlit entry point. Email contents stay in the current session."""

import sys
from pathlib import Path

import streamlit as st

# Streamlit runs this file as a script; make package imports work from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MAX_BODY_CHARS, MAX_SUBJECT_CHARS, ConfigurationError, ModelConfig
from app.features import find_warning_signs
from app.model_loader import load_predictor
from app.predictor import Email

DEMO_NOTICE = "DEMO MODE — NOT A REAL AI PREDICTION"


HERO = """
<nav class="pg-nav" id="home" aria-label="Main navigation">
  <a class="pg-brand" href="#home" target="_self"><span class="pg-logo" aria-hidden="true"></span>
    <span>PhishGuard <strong>AI</strong></span></a>
  <div class="pg-links">
    <a href="#home" target="_self">Home</a>
    <a href="#scanner" target="_self">Email Scanner</a>
    <a href="#about" target="_self">About</a>
    <span class="pg-link-placeholder" title="Public repository forthcoming">GitHub <span aria-hidden="true">·</span> Soon</span>
  </div>
</nav>
<section class="pg-hero" aria-labelledby="hero-heading">
  <div class="pg-hero-copy">
    <div class="pg-kicker">CSI4900 Honours Project</div>
    <h1 id="hero-heading">Detect Phishing <span>Before It Reaches You.</span></h1>
    <p>AI-powered email security analysis using Natural Language Processing and Machine Learning.</p>
    <div class="pg-actions">
      <a class="pg-primary" href="#scanner" target="_self">SCAN AN EMAIL</a>
      <a class="pg-secondary" href="#about" target="_self">HOW IT WORKS</a>
    </div>
  </div>
  <div class="pg-art" aria-hidden="true">
    <div class="pg-orbit"></div><span class="pg-node a"></span><span class="pg-node b"></span>
    <span class="pg-node c"></span><div class="pg-shield"><div class="pg-envelope"></div></div>
  </div>
</section>
"""

ABOUT = """
<section id="about" class="pg-section" aria-labelledby="about-heading">
  <h2 id="about-heading">How it works</h2>
  <div class="pg-about">
    <div><h3>What is phishing?</h3>
      <p>Phishing emails impersonate trusted people or organizations to coax recipients into opening a link,
      disclosing sensitive information, or making a payment.</p></div>
    <div><h3>What the project investigates</h3>
      <p>This CSI4900 project compares traditional machine learning with DistilBERT to see how well they
      distinguish phishing from legitimate email. Natural language processing helps a model recognize patterns
      in message text. The scanner uses the frozen Naive Bayes V2 model selected using external Dataset C.</p></div>
  </div>
  <p>AI predictions may be incorrect. Do not rely on this tool as the sole basis for security decisions.
  Verify unexpected requests through a trusted channel.</p>
</section>
<footer class="pg-footer">
  <strong>PhishGuard AI</strong>
  <p>University of Ottawa · CSI4900 Honours Project · Educational and research demonstration</p>
  <p>Student research project. For official university security assistance, use university support channels.</p>
  <p>Privacy: The server processes text during the session. The demo does not intentionally retain it
  permanently or send it to third-party APIs. Use synthetic examples and avoid submitting sensitive information.</p>
</footer>
"""

def clear_input():
    st.session_state.subject = ""
    st.session_state.body = ""
    st.session_state.pop("analysis", None)


def show_result(result, signs):
    st.subheader("Classification result")
    message = f"Predicted class · {result.label}"
    if result.label_id == 1:
        st.warning(message)
    else:
        st.success(message)
    st.caption(f"{result.model_name} · {'Demo Mode' if result.is_demo else 'Trained model'}")
    score_label, score_format = {
        "demo": ("Mock phishing score", ".2f"),
        "score": ("Uncalibrated phishing score", ".6f"),
        "probability": ("Calibrated phishing probability", ".1%"),
    }[result.score_kind]
    score_col, threshold_col = st.columns(2)
    score_col.metric(score_label, format(result.phishing_score, score_format))
    threshold_col.metric("Decision threshold", format(result.threshold, score_format))
    if result.is_demo:
        st.caption("Invented cue weights produce this demo score. It has no probability interpretation.")

    if not result.is_demo:
        st.caption("The phishing score is not a calibrated probability. Predictions may be wrong; verify suspicious emails independently.")

    st.subheader("Potential warning signs")
    st.caption("Rule-based observations about the text. Review each observation in context.")
    if signs:
        for sign in signs:
            st.write(f"**{sign.title}** — {sign.detail}")
    else:
        st.write("No configured warning signs were found. An email can still be unsafe.")


def main():
    st.set_page_config(page_title="PhishGuard AI | Email Scanner", page_icon="🛡️", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    st.html(HERO)
    st.html("""
        <section id="scanner" class="pg-section" aria-labelledby="scanner-heading">
          <h2 id="scanner-heading">Email Scanner</h2>
          <p>Paste an email subject, body, or both. The scanner does not open links.</p>
        </section>
    """)

    try:
        config = ModelConfig.from_environment()
        predictor = load_predictor(config)
    except ConfigurationError:
        st.error("The scanner is unavailable. Check the frozen model files and backend configuration.")
        st.html(ABOUT)
        return

    if config.backend == "demo":
        st.warning(DEMO_NOTICE)

    st.subheader("Email input")
    with st.container(key="scanner-card", border=True), st.form("email"):
        subject = st.text_input("Email Subject", key="subject", max_chars=MAX_SUBJECT_CHARS)
        body = st.text_area("Email Body", key="body", height=240, max_chars=MAX_BODY_CHARS)
        analyze, clear = st.columns(2)
        submitted = analyze.form_submit_button("Analyze Email", type="primary")
        clear.form_submit_button("Clear Input", on_click=clear_input)

    if submitted:
        st.session_state.pop("analysis", None)
        try:
            email = Email(subject, body)
        except ValueError as error:
            st.error(str(error))
        else:
            try:
                st.session_state.analysis = predictor.predict(email), find_warning_signs(email)
            except Exception:
                st.error("The scan could not finish. Please try again.")

    if "analysis" in st.session_state:
        with st.container(key="result-card", border=True):
            show_result(*st.session_state.analysis)

    st.html(ABOUT)


if __name__ == "__main__":
    main()

