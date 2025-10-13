import nltk
import os

nltk_data_dir = "/code/nltk_data"  # you can change this to /tmp/nltk_data
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.append(nltk_data_dir)

# Download required datasets
nltk.download("punkt", download_dir=nltk_data_dir)
nltk.download("averaged_perceptron_tagger", download_dir=nltk_data_dir)
