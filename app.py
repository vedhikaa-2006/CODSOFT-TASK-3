from flask import Flask, render_template, request
import torch
import os
from PIL import Image
from core.model import ImageCaptioner

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ai_engine = ImageCaptioner(device)

@app.route('/', methods=['GET', 'POST'])
def index():
    caption = ""
    image_url = None
    
    if request.method == 'POST':
        file = request.files['image']
        if file:
            filename = file.filename
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            
            raw_image = Image.open(file_path).convert("RGB")
            
            
            caption = ai_engine.generate(raw_image)
            image_url = filename

    return render_template('index.html', caption=caption, image_url=image_url)

if __name__ == '__main__':
    app.run(debug=True)