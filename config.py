import torch

class Config:
    # Model Settings
    EMBED_SIZE = 512
    NHEAD = 8
    NUM_LAYERS = 6
    MAX_LEN = 25
    
    # Paths
    VOCAB_PATH = 'utils/vocab.json'
    MODEL_WEIGHTS = 'weights/best_model.pth'
    UPLOAD_FOLDER = 'static/uploads'
    
    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set secret key for Flask sessions if needed
SECRET_KEY = "vision_cap_secret_key"