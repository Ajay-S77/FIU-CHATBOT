import sys
import os

# Add root directory to sys.path to allow importing from main.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
