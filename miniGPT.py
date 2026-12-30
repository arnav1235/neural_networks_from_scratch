import torch
torch.manual_seed(42)
from transformer_from_scratch import (Adam,PositionalEmbedding,Embedding,
                                 TransformerBlock,LayerNorm,VocabularyProjection)
from transformer_from_scratch import device
class GPT:
    def __init__(self,learning_rate,d:int,seq_length:int,n_head:int,n_blocks:int,vocab_size:int):
        self.embedding=Embedding(vocab_size,d)
        self.positional_embedding=PositionalEmbedding(seq_length,d)
        self.blocks=[TransformerBlock(d,n_head) for _ in range(n_blocks)]
        self.ln_f=LayerNorm(d)
        self.vocab_projection=VocabularyProjection(d,vocab_size)
        parameters = (self.embedding.parameters()+ self.positional_embedding.parameters())
        for block in self.blocks:
            parameters += block.parameters()
        parameters+=self.ln_f.parameters()
        parameters +=self.vocab_projection.parameters()
        self.parameters=parameters
        self.adam=Adam(self.parameters,learning_rate)
    def forward(self,tokens):
        self.embedding.forward(tokens)
        self.positional_embedding.forward(self.embedding.output)
        output=self.positional_embedding.output
        for block in self.blocks:
            block.forward(output)
            output=block.output
        self.ln_f.forward(output)
        self.vocab_projection.forward(self.ln_f.output)
        self.logits=self.vocab_projection.output
        return self.logits
    def backward(self,dvalues):
        self.vocab_projection.backward(dvalues)
        self.ln_f.backward(self.vocab_projection.dinputs)
        dvals=self.ln_f.dinputs
        for block in reversed(self.blocks):
            block.backward(dvals)
            dvals=block.dinputs
        self.positional_embedding.backward(dvals)
        self.embedding.backward(self.positional_embedding.dinputs)
        gradients = (self.embedding.gradients()+ self.positional_embedding.gradients())
        for block in self.blocks:
            gradients += block.gradients()
        gradients+=self.ln_f.gradients()
        gradients +=self.vocab_projection.gradients()
        self.gradients=gradients
    def optimize(self):
        self.adam.optimize(self.gradients)



        
