from transformers import BlipProcessor, BlipForConditionalGeneration

class ImageCaptioner:
    def __init__(self, device):
        # This downloads the professional weights (approx 900MB)
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
        self.device = device

    def generate(self, raw_image):
        # Prepare the image for the model
        inputs = self.processor(raw_image, return_tensors="pt").to(self.device)
        
        # Generate the caption
        out = self.model.generate(**inputs)
        
        # Decode the numbers back into words
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption