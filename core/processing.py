import torch
from torchvision import transforms

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def generate_caption(model, image, vocab, max_len=20):
    
    model.eval() 
    
    device = next(model.parameters()).device
    image = image.to(device)
    
    result_caption = [vocab['<SOS>']]
    inv_vocab = {v: k for k, v in vocab.items()}
    
    
    with torch.no_grad():
        features = model.encoder(image) 
        
        for _ in range(max_len):
            tgt_tensor = torch.LongTensor(result_caption).unsqueeze(0).to(device)
            output = model.decoder(features, tgt_tensor)
            best_guess = output.argmax(2)[:, -1].item()
            
            if len(result_caption) > 0 and best_guess == result_caption[-1]:
                break
            result_caption.append(best_guess)
            
    return " ".join([inv_vocab[i] for i in result_caption if i not in [vocab['<SOS>'], vocab['<EOS>'], vocab['<PAD>']]])