from transformers import BlipProcessor, BlipForConditionalGeneration

class ImageCaptioner:
    def __init__(self, device):
        
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
        self.device = device

    def generate(self, raw_image):
        
        inputs = self.processor(raw_image, return_tensors="pt").to(self.device)
        
        
        out = self.model.generate(**inputs)
        
        
        caption = self.processor.decode(out[0], skip_special_tokens=True)
        return caption