# core/__init__.py

from .model import ImageCaptioner
from .processing import get_transform, generate_caption

# This makes it so in app.py you can just do:
# from core import ImageCaptioner, generate_caption