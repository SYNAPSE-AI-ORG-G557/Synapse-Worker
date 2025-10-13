#!/usr/bin/env python3
"""
Simple script to download NLTK data
"""
import os
import sys

def download_nltk_data():
    try:
        import nltk
        nltk_data_dir = '/app/nltk_data'
        
        # Create directory if it doesn't exist
        os.makedirs(nltk_data_dir, exist_ok=True)
        
        # Download required NLTK data
        nltk.download('punkt', download_dir=nltk_data_dir)
        nltk.download('averaged_perceptron_tagger', download_dir=nltk_data_dir)
        nltk.download('wordnet', download_dir=nltk_data_dir)
        
        print('NLTK data downloaded successfully')
        return True
        
    except ImportError:
        print('NLTK not available, skipping download')
        return False
    except Exception as e:
        print('NLTK download failed:', str(e))
        return False

if __name__ == '__main__':
    success = download_nltk_data()
    sys.exit(0 if success else 1)
