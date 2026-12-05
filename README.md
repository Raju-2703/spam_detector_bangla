# Bangla + English Spam Detector (Naive Bayes)

Files
- scratch_nb.py      Naive Bayes written from scratch (no sklearn)
- train.py           trains + compares 4 models, makes comparison chart
- app.py             Streamlit live demo
- bangla_sample.csv  small Bangla/Banglish spam+ham starter data (extend it!)
- spam.csv           (NOT included) download from Kaggle: SMS Spam Collection Dataset

Run (Colab)
  !unzip spam_project.zip           # then upload spam.csv into the spam_project folder
  %cd spam_project
  !pip install -q scikit-learn pandas matplotlib joblib
  !python train.py spam.csv bangla_sample.csv

Run (own PC)
  pip install -r requirements.txt
  python train.py spam.csv bangla_sample.csv
  streamlit run app.py

Deploy (Streamlit Community Cloud, free)
  1. Make a GitHub repo and upload: app.py, scratch_nb.py, train.py, bangla_sample.csv,
     spam.csv (Kaggle), requirements.txt   (do NOT upload .joblib/.pkl; app trains itself on first launch)
  2. share.streamlit.io -> sign in with GitHub -> New app -> pick repo, main file = app.py -> Deploy
