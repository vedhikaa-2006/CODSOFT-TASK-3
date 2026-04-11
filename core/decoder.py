import torch
import torch.nn as nn

class DecoderTransformer(nn.Module):
    def __init__(self, vocab_size, embed_size, nhead, num_layers):
        super(DecoderTransformer, self).__init__()
        
        # Word Embedding Layer
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # Positional Encoding (helps Transformer understand word order)
        self.positional_encoding = nn.Parameter(torch.randn(1, 100, embed_size))
        
        # The Transformer block
        self.transformer = nn.Transformer(
            d_model=embed_size, 
            nhead=nhead, 
            num_encoder_layers=num_layers, 
            num_decoder_layers=num_layers,
            batch_first=True
        )
        
        # Final layer to map back to vocabulary words
        self.fc_out = nn.Linear(embed_size, vocab_size)

    def forward(self, features, captions):
        # features: (batch_size, embed_size) -> (batch_size, 1, embed_size)
        # captions: (batch_size, seq_len)
        
        batch_size, seq_len = captions.shape
        
        # Embed the words
        word_embeddings = self.embedding(captions) # (batch, seq_len, embed_size)
        
        # Add positional info to words
        word_embeddings = word_embeddings + self.positional_encoding[:, :seq_len, :]
        
        # The image features act as the "Source" for the Transformer
        image_features = features.unsqueeze(1) # (batch, 1, embed_size)
        
        # Pass through Transformer
        # tgt_mask ensures the model doesn't "cheat" by looking at future words
        tgt_mask = self.transformer.generate_square_subsequent_mask(seq_len).to(captions.device)
        
        output = self.transformer(image_features, word_embeddings, tgt_mask=tgt_mask)
        
        return self.fc_out(output)