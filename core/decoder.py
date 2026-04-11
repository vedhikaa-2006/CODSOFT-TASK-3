import torch
import torch.nn as nn

class DecoderTransformer(nn.Module):
    def __init__(self, vocab_size, embed_size, nhead, num_layers):
        super(DecoderTransformer, self).__init__()
        
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        
        self.positional_encoding = nn.Parameter(torch.randn(1, 100, embed_size))
        
        
        self.transformer = nn.Transformer(
            d_model=embed_size, 
            nhead=nhead, 
            num_encoder_layers=num_layers, 
            num_decoder_layers=num_layers,
            batch_first=True
        )
        
        
        self.fc_out = nn.Linear(embed_size, vocab_size)

    def forward(self, features, captions):
        
        
        batch_size, seq_len = captions.shape
        
        
        word_embeddings = self.embedding(captions) 
        
        
        word_embeddings = word_embeddings + self.positional_encoding[:, :seq_len, :]
        
        image_features = features.unsqueeze(1) 
        
        
        tgt_mask = self.transformer.generate_square_subsequent_mask(seq_len).to(captions.device)
        
        output = self.transformer(image_features, word_embeddings, tgt_mask=tgt_mask)
        
        return self.fc_out(output)