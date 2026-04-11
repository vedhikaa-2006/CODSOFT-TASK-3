import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super(EncoderCNN, self).__init__()
        # Load pre-trained ResNet50
        resnet = models.resnet50(pretrained=True)
        
        # Freeze parameters so we don't retrain ResNet (save time/memory)
        for param in resnet.parameters():
            param.requires_grad = False
            
        # Remove the final classification layer (the 'fc' layer)
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        
        # Add a linear layer to transform ResNet features to our embed_size
        self.embed = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)

    def forward(self, images):
        # features shape: (batch_size, 2048, 1, 1)
        features = self.resnet(images)
        
        # Flatten for the linear layer: (batch_size, 2048)
        features = features.view(features.size(0), -1)
        
        # Map to embedding space: (batch_size, embed_size)
        features = self.bn(self.embed(features))
        return features