# PhishGuard AI

Student research demonstration for the University of Ottawa CSI4900 Honours Project.
Uses the frozen Naive Bayes V2 TF-IDF pipeline and the validation-selected threshold
(0.557420252393563). Warning signs are independent text rules, not classifier inputs.
Scores are uncalibrated; predictions can be incorrect. Use synthetic messages.

Install Python 3.12 and run from the repository root:

    python -m pip install -r app/requirements.txt
    python -m streamlit run app/app.py --server.address=127.0.0.1
    python -m unittest discover -s app/tests -v

For Streamlit Community Cloud, use app/app.py and Python 3.12.
The frozen model and configuration are in models/final; no training data or secrets
are required. The model checksum and threshold are checked before loading.
The explicit CSI4900_BACKEND=demo option retains the labeled mock for testing only.
No automatic fallback to mock predictions occurs.
