# PhishGuard AI

Student research demonstration for the University of Ottawa CSI4900 Honours Project.
Use synthetic messages. The demo uses fixed mock scores and separate text rules.

Install Python 3.11 and run from the repository root:

    python -m pip install -r app/requirements.txt
    python -m streamlit run app/app.py --server.address=127.0.0.1
    python -m unittest discover -s app/tests -v

For Streamlit Community Cloud, set the entrypoint to app/app.py and select Python 3.11.
Demo Mode requires no secrets or model files.
