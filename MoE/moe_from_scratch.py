import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from datasets import load_dataset
import math
import matplotlib.pyplot as plt
import numpy as np

# --- 1. MoE Components (From Scratch) ---

class FeedForward(nn.Module):
    """A simple feed-forward network, used as an expert."""
    def __init__(self, d_model, d_ffn, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class LoadBalancerLoss(nn.Module):
    """
    Computes the load balancing loss for MoE models, as described in
    the Switch Transformer paper (alpha * P.mean() * f.mean()).
    This loss encourages tokens to be spread evenly across experts.
    
    alpha is a hyperparameter (e.g., 0.01)
    """
    def __init__(self, num_experts, alpha=0.01):
        super().__init__()
        self.num_experts = num_experts
        self.alpha = alpha

    def forward(self, gating_logits, expert_indices):
        """
        Args:
            gating_logits (torch.Tensor): Logits from the gating network
                                          (shape: [num_tokens, num_experts])
            expert_indices (torch.Tensor): Indices of the chosen expert(s) for each token
                                           (shape: [num_tokens, top_k])
        """
        if self.num_experts == 1:
            return torch.tensor(0.0, device=gating_logits.device)

        # f_i: Fraction of tokens dispatched to expert i
        # P_i: Fraction of the router's probability mass allocated to expert i
        
        # Calculate f_i
        top_1_indices = expert_indices[:, 0]
        f_i = F.one_hot(top_1_indices, self.num_experts).float().mean(0)
        
        # Calculate P_i
        # Probabilities of the gating network
        gating_probs = torch.softmax(gating_logits, dim=-1)
        p_i = gating_probs.mean(0)
        
        # Calculate loss       
        load_balance_loss = self.alpha * self.num_experts * torch.mean(f_i) * torch.mean(p_i)
        
        return load_balance_loss

class MoELayer(nn.Module):
    """
    A sparse Mixture-of-Experts layer.
    Replaces the FFN block in a Transformer layer.
    
    Implements two routing algorithms:
    1. 'topk': Token-choice Top-K routing (learnable).
    2. 'hash': A simple, non-learnable hash-based routing.
    """
    def __init__(self, d_model, num_experts, d_ffn, top_k=2, router_type='topk'):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.router_type = router_type
        
        self.experts = nn.ModuleList(
            [FeedForward(d_model, d_ffn) for _ in range(num_experts)]
        )
        
        # Gating network (learnable)
        self.gating = nn.Linear(d_model, num_experts)
        
        # Load balancer
        self.load_balancer = LoadBalancerLoss(num_experts)
        
        # For visualization
        self.expert_usage = torch.zeros(num_experts)

    def forward(self, x):
        """
        Forward pass for the MoE layer.
        
        x shape: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model) # (batch * seq_len, d_model)
        num_tokens = x_flat.shape[0]
        
        aux_loss = torch.tensor(0.0, device=x.device)
        output_flat = torch.zeros_like(x_flat)
        
        if self.router_type == 'topk':
            # --- Top-K Routing ---
            gating_logits = self.gating(x_flat) # (num_tokens, num_experts)
            gating_probs = torch.softmax(gating_logits, dim=-1)
            
            # Find top-k experts and their weights
            top_k_weights, top_k_indices = torch.topk(gating_probs, self.top_k, dim=-1)
            
            # Normalize top-k weights
            top_k_weights = top_k_weights / torch.sum(top_k_weights, dim=-1, keepdim=True)
            
            # Update expert usage for visualization (use top-1 expert)
            if self.training:
                top_1_indices = top_k_indices[:, 0]
                counts = top_1_indices.bincount(minlength=self.num_experts).float()
                self.expert_usage += counts.detach().cpu()
            
            # Compute load balancing loss
            aux_loss = self.load_balancer(gating_logits, top_k_indices)

            # Route tokens to experts
            for k in range(self.top_k):
                expert_indices = top_k_indices[:, k]
                weights = top_k_weights[:, k].unsqueeze(-1) # (num_tokens, 1)
                
                # Create a mask for each expert and dispatch tokens
                for i in range(self.num_experts):
                    mask = (expert_indices == i)
                    if torch.any(mask):
                        tokens_for_expert = x_flat[mask]
                        expert_output = self.experts[i](tokens_for_expert)
                        
                        # Add weighted output
                        output_flat.index_add_(0, mask.nonzero(as_tuple=True)[0], expert_output * weights[mask])

        elif self.router_type == 'hash':
            # --- Hash Routing ---
            # A simple, non-learnable, deterministic hash.
            
            with torch.no_grad():
                token_sums = torch.sum(x_flat, dim=-1, dtype=torch.long)
                expert_indices = torch.abs(token_sums) % self.num_experts
            
            if self.training:
                counts = expert_indices.bincount(minlength=self.num_experts).float()
                self.expert_usage += counts.detach().cpu()

            # Dispatch tokens (top_k=1 for hash)
            for i in range(self.num_experts):
                mask = (expert_indices == i)
                if torch.any(mask):
                    tokens_for_expert = x_flat[mask]
                    output_flat.index_add_(0, mask.nonzero(as_tuple=True)[0], self.experts[i](tokens_for_expert))
        
        else:
            raise ValueError(f"Unknown router_type: {self.router_type}")

        return output_flat.view(batch_size, seq_len, d_model), aux_loss

# --- 2. Custom Transformer Components (to insert MoE) ---

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """x shape: (batch, seq_len, d_model)"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class CustomEncoderLayer(nn.Module):
    """
    A Transformer Encoder layer, modified to use our MoELayer
    instead of the standard FFN.
    """
    def __init__(self, d_model, nhead, num_experts, d_ffn, top_k=2, router_type='topk', dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.moe_layer = MoELayer(d_model, num_experts, d_ffn, top_k, router_type)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # Multi-Head Attention
        src_attn, _ = self.self_attn(src, src, src, 
                                     attn_mask=src_mask,
                                     key_padding_mask=src_key_padding_mask)
        src = src + self.dropout1(src_attn)
        src = self.norm1(src)
        
        # MoE Layer
        src_moe, aux_loss = self.moe_layer(src)
        src = src + self.dropout2(src_moe)
        src = self.norm2(src)
        
        return src, aux_loss

class CustomDecoderLayer(nn.Module):
    """
    A Transformer Decoder layer, modified to use our MoELayer.
    """
    def __init__(self, d_model, nhead, num_experts, d_ffn, top_k=2, router_type='topk', dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.moe_layer = MoELayer(d_model, num_experts, d_ffn, top_k, router_type)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, 
                tgt_key_padding_mask=None, memory_key_padding_mask=None):
        
        # Self-Attention
        tgt_attn, _ = self.self_attn(tgt, tgt, tgt,
                                     attn_mask=tgt_mask,
                                     key_padding_mask=tgt_key_padding_mask)
        tgt = tgt + self.dropout1(tgt_attn)
        tgt = self.norm1(tgt)
        
        # Encoder-Decoder Attention
        tgt_cross_attn, _ = self.multihead_attn(tgt, memory, memory,
                                                attn_mask=memory_mask,
                                                key_padding_mask=memory_key_padding_mask)
        tgt = tgt + self.dropout2(tgt_cross_attn)
        tgt = self.norm2(tgt)
        
        # MoE Layer
        tgt_moe, aux_loss = self.moe_layer(tgt)
        tgt = tgt + self.dropout3(tgt_moe)
        tgt = self.norm3(tgt)
        
        return tgt, aux_loss

# --- 3. Full MoE Transformer Model ---

class MoETransformer(nn.Module):
    """
    A full Encoder-Decoder Transformer model using our Custom MoE layers.
    """
    def __init__(self, vocab_size, d_model, nhead, num_encoder_layers, num_decoder_layers,
                 num_experts, d_ffn, top_k=2, router_type='topk', dropout=0.1):
        super().__init__()
        self.d_model = d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        self.pos_decoder = PositionalEncoding(d_model, dropout=dropout)
        
        encoder_layer = CustomEncoderLayer(d_model, nhead, num_experts, d_ffn, top_k, router_type, dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)
        
        decoder_layer = CustomDecoderLayer(d_model, nhead, num_experts, d_ffn, top_k, router_type, dropout)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
        
        self.fc_out = nn.Linear(d_model, vocab_size)
        
        self.router_type = router_type
        self.num_experts = num_experts
        
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_pad_mask, tgt_pad_mask, tgt_mask):
        src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
        tgt_emb = self.pos_decoder(self.embedding(tgt) * math.sqrt(self.d_model))
        
        # --- Manual Encoder Forward ---
        memory = src_emb
        total_enc_aux_loss = torch.tensor(0.0, device=src.device)
        for mod in self.transformer_encoder.layers:
            memory, aux_loss = mod(memory, src_key_padding_mask=src_pad_mask)
            total_enc_aux_loss += aux_loss

        # --- Manual Decoder Forward ---
        output = tgt_emb
        total_dec_aux_loss = torch.tensor(0.0, device=tgt.device)
        for mod in self.transformer_decoder.layers:
            output, aux_loss = mod(output, memory, 
                                   tgt_mask=tgt_mask,
                                   tgt_key_padding_mask=tgt_pad_mask,
                                   memory_key_padding_mask=src_pad_mask)
            total_dec_aux_loss += aux_loss
            
        output = self.fc_out(output)
        total_aux_loss = total_enc_aux_loss + total_dec_aux_loss
        
        return output, total_aux_loss
    
    def get_expert_usage(self):
        """Helper to collect expert usage from all MoE layers."""
        usage_data = {}
        for i, mod in enumerate(self.transformer_encoder.layers):
            usage_data[f'enc_layer_{i}'] = mod.moe_layer.expert_usage.clone()
            mod.moe_layer.expert_usage.zero_() # Reset after collecting
            
        for i, mod in enumerate(self.transformer_decoder.layers):
            usage_data[f'dec_layer_{i}'] = mod.moe_layer.expert_usage.clone()
            mod.moe_layer.expert_usage.zero_() # Reset after collecting
        
        return usage_data

# --- 4. Data, Training, and Visualization ---

# Will use T5 tokenizer for simplicity
TOKENIZER_NAME = "google-t5/t5-base"
MAX_LEN_SRC = 512
MAX_LEN_TGT = 128
PAD_IDX = 0

class XSumDataset(Dataset):
    def __init__(self, dataset_split):
        self.dataset = dataset_split
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        global PAD_IDX
        PAD_IDX = self.tokenizer.pad_token_id

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        src_text = item['document']
        tgt_text = item['summary']
        
        src_tokenized = self.tokenizer(src_text, max_length=MAX_LEN_SRC, padding='max_length', truncation=True, return_tensors='pt')
        tgt_tokenized = self.tokenizer(tgt_text, max_length=MAX_LEN_TGT, padding='max_length', truncation=True, return_tensors='pt')
        
        return {
            "src": src_tokenized['input_ids'].squeeze(),
            "src_mask": src_tokenized['attention_mask'].squeeze().bool(),
            "tgt": tgt_tokenized['input_ids'].squeeze(),
            "tgt_mask": tgt_tokenized['attention_mask'].squeeze().bool()
        }

def create_transformer_masks(src_pad_mask, tgt_pad_mask, device):
    """Creates the masks needed by nn.Transformer."""
    # Invert padding masks: nn.Transformer wants True for padded tokens
    src_key_padding_mask = ~src_pad_mask
    tgt_key_padding_mask = ~tgt_pad_mask
    
    # Create target mask for decoder (subsequent mask)
    tgt_seq_len = tgt_pad_mask.shape[1]
    tgt_sub_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len).to(device)
    
    return src_key_padding_mask, tgt_key_padding_mask, tgt_sub_mask

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_main_loss = 0
    total_aux_loss = 0
    
    for i, batch in enumerate(dataloader):
        src = batch['src'].to(device)
        tgt = batch['tgt'].to(device)
        src_pad_mask = batch['src_mask'].to(device)
        tgt_pad_mask = batch['tgt_mask'].to(device)
        
        # Create target for loss (shifted right)
        # tgt_input is all but last token, tgt_out is all but first
        tgt_input = tgt[:, :-1]
        tgt_out = tgt[:, 1:]
        tgt_pad_mask_input = tgt_pad_mask[:, :-1]
        tgt_pad_mask_out = tgt_pad_mask[:, 1:]
        
        src_key_pad_mask, tgt_key_pad_mask, tgt_sub_mask = create_transformer_masks(
            src_pad_mask, tgt_pad_mask_input, device
        )
        
        # Forward pass
        logits, aux_loss = model(
            src, 
            tgt_input, 
            src_key_pad_mask, 
            tgt_key_pad_mask, 
            tgt_sub_mask
        )
        
        # Calculate main loss
        optimizer.zero_grad()
        main_loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))
        
        # Total loss
        total_loss = main_loss + aux_loss
        
        total_loss.backward()
        optimizer.step()
        
        total_main_loss += main_loss.item()
        total_aux_loss += aux_loss.item()
        
        if i % 10 == 0: # Log every 10 steps
            print(f"  Step {i:03d}: Main Loss: {main_loss.item():.4f} | Aux Loss: {aux_loss.item():.4f}")
            
        if i >= 50:
            print("--- Ending epoch early for demonstration ---")
            break
            
    return total_main_loss / (i+1), total_aux_loss / (i+1)

def visualize_expert_usage(expert_usage_history):
    """
    Task 4: Visualize expert usage.
    This plots the total usage counts for each expert over time.
    """
    print("\n--- Task 4: Visualizing Expert Usage ---")
    
    if not expert_usage_history:
        print("No expert usage data collected.")
        return

    # Aggregate usage data across all layers and stepsimport torch
    import torch.nn as nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer
    from datasets import load_dataset
    import math
    import matplotlib.pyplot as plt
    import numpy as np
    
    # --- 1. MoE Components (From Scratch) ---
    
    class FeedForward(nn.Module):
        """A simple feed-forward network, used as an expert."""
        def __init__(self, d_model, d_ffn, dropout=0.1):
            super().__init__()
            self.linear1 = nn.Linear(d_model, d_ffn)
            self.dropout = nn.Dropout(dropout)
            self.linear2 = nn.Linear(d_ffn, d_model)
    
        def forward(self, x):
            return self.linear2(self.dropout(F.relu(self.linear1(x))))
    
    class LoadBalancerLoss(nn.Module):
        """
        Computes the load balancing loss for MoE models, as described in
        the Switch Transformer paper (alpha * P.mean() * f.mean()).
        This loss encourages tokens to be spread evenly across experts.
        
        alpha is a hyperparameter (e.g., 0.01)
        """
        def __init__(self, num_experts, alpha=0.01):
            super().__init__()
            self.num_experts = num_experts
            self.alpha = alpha
    
        def forward(self, gating_logits, expert_indices):
            """
            Args:
                gating_logits (torch.Tensor): Logits from the gating network
                                              (shape: [num_tokens, num_experts])
                expert_indices (torch.Tensor): Indices of the chosen expert(s) for each token
                                               (shape: [num_tokens, top_k])
            """
            if self.num_experts == 1:
                return torch.tensor(0.0, device=gating_logits.device)
    
            # f_i: Fraction of tokens dispatched to expert i
            # P_i: Fraction of the router's probability mass allocated to expert i
            
            # Calculate f_i
            top_1_indices = expert_indices[:, 0]
            f_i = F.one_hot(top_1_indices, self.num_experts).float().mean(0)
            
            # Calculate P_i
            # Probabilities of the gating network
            gating_probs = torch.softmax(gating_logits, dim=-1)
            p_i = gating_probs.mean(0)
            
            # Calculate loss       
            load_balance_loss = self.alpha * self.num_experts * torch.mean(f_i) * torch.mean(p_i)
            
            return load_balance_loss
    
    class MoELayer(nn.Module):
        """
        A sparse Mixture-of-Experts layer.
        Replaces the FFN block in a Transformer layer.
        
        Implements two routing algorithms:
        1. 'topk': Token-choice Top-K routing (learnable).
        2. 'hash': A simple, non-learnable hash-based routing.
        """
        def __init__(self, d_model, num_experts, d_ffn, top_k=2, router_type='topk'):
            super().__init__()
            self.d_model = d_model
            self.num_experts = num_experts
            self.top_k = top_k
            self.router_type = router_type
            
            self.experts = nn.ModuleList(
                [FeedForward(d_model, d_ffn) for _ in range(num_experts)]
            )
            
            # Gating network (learnable)
            self.gating = nn.Linear(d_model, num_experts)
            
            # Load balancer
            self.load_balancer = LoadBalancerLoss(num_experts)
            
            # For visualization
            self.expert_usage = torch.zeros(num_experts)
    
        def forward(self, x):
            """
            Forward pass for the MoE layer.
            
            x shape: (batch_size, seq_len, d_model)
            """
            batch_size, seq_len, d_model = x.shape
            x_flat = x.view(-1, d_model) # (batch * seq_len, d_model)
            num_tokens = x_flat.shape[0]
            
            aux_loss = torch.tensor(0.0, device=x.device)
            output_flat = torch.zeros_like(x_flat)
            
            if self.router_type == 'topk':
                # --- Top-K Routing ---
                gating_logits = self.gating(x_flat) # (num_tokens, num_experts)
                gating_probs = torch.softmax(gating_logits, dim=-1)
                
                # Find top-k experts and their weights
                top_k_weights, top_k_indices = torch.topk(gating_probs, self.top_k, dim=-1)
                
                # Normalize top-k weights
                top_k_weights = top_k_weights / torch.sum(top_k_weights, dim=-1, keepdim=True)
                
                # Update expert usage for visualization (use top-1 expert)
                if self.training:
                    top_1_indices = top_k_indices[:, 0]
                    counts = top_1_indices.bincount(minlength=self.num_experts).float()
                    self.expert_usage += counts.detach().cpu()
                
                # Compute load balancing loss
                aux_loss = self.load_balancer(gating_logits, top_k_indices)
    
                # Route tokens to experts
                for k in range(self.top_k):
                    expert_indices = top_k_indices[:, k]
                    weights = top_k_weights[:, k].unsqueeze(-1) # (num_tokens, 1)
                    
                    # Create a mask for each expert and dispatch tokens
                    for i in range(self.num_experts):
                        mask = (expert_indices == i)
                        if torch.any(mask):
                            tokens_for_expert = x_flat[mask]
                            expert_output = self.experts[i](tokens_for_expert)
                            
                            # Add weighted output
                            # We use .index_add_ to add outputs to the correct positions
                            # This is safer than output_flat[mask] += ...
                            output_flat.index_add_(0, mask.nonzero(as_tuple=True)[0], expert_output * weights[mask])
    
            elif self.router_type == 'hash':
                # --- Hash Routing ---
                # A simple, non-learnable, deterministic hash.
                # This is just for demonstration as requested.
                # We use the sum of token values (modulo num_experts) as the hash.
                
                with torch.no_grad():
                    token_sums = torch.sum(x_flat, dim=-1, dtype=torch.long)
                    expert_indices = torch.abs(token_sums) % self.num_experts
                
                if self.training:
                    counts = expert_indices.bincount(minlength=self.num_experts).float()
                    self.expert_usage += counts.detach().cpu()
    
                # Dispatch tokens (top_k=1 for hash)
                for i in range(self.num_experts):
                    mask = (expert_indices == i)
                    if torch.any(mask):
                        tokens_for_expert = x_flat[mask]
                        output_flat.index_add_(0, mask.nonzero(as_tuple=True)[0], self.experts[i](tokens_for_expert))
            
            else:
                raise ValueError(f"Unknown router_type: {self.router_type}")
    
            return output_flat.view(batch_size, seq_len, d_model), aux_loss
    
    # --- 2. Custom Transformer Components (to insert MoE) ---
    
    class PositionalEncoding(nn.Module):
        """Standard sinusoidal positional encoding."""
        def __init__(self, d_model, max_len=5000, dropout=0.1):
            super().__init__()
            self.dropout = nn.Dropout(p=dropout)
            
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0) # (1, max_len, d_model)
            self.register_buffer('pe', pe)
    
        def forward(self, x):
            """x shape: (batch, seq_len, d_model)"""
            x = x + self.pe[:, :x.size(1), :]
            return self.dropout(x)
    
    class CustomEncoderLayer(nn.Module):
        """
        A Transformer Encoder layer, modified to use our MoELayer
        instead of the standard FFN.
        """
        def __init__(self, d_model, nhead, num_experts, d_ffn, top_k=2, router_type='topk', dropout=0.1):
            super().__init__()
            self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.moe_layer = MoELayer(d_model, num_experts, d_ffn, top_k, router_type)
            
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout1 = nn.Dropout(dropout)
            self.dropout2 = nn.Dropout(dropout)
    
        def forward(self, src, src_mask=None, src_key_padding_mask=None):
            # Multi-Head Attention
            src_attn, _ = self.self_attn(src, src, src, 
                                         attn_mask=src_mask,
                                         key_padding_mask=src_key_padding_mask)
            src = src + self.dropout1(src_attn)
            src = self.norm1(src)
            
            # MoE Layer
            src_moe, aux_loss = self.moe_layer(src)
            src = src + self.dropout2(src_moe)
            src = self.norm2(src)
            
            return src, aux_loss
    
    class CustomDecoderLayer(nn.Module):
        """
        A Transformer Decoder layer, modified to use our MoELayer.
        """
        def __init__(self, d_model, nhead, num_experts, d_ffn, top_k=2, router_type='topk', dropout=0.1):
            super().__init__()
            self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.moe_layer = MoELayer(d_model, num_experts, d_ffn, top_k, router_type)
    
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.norm3 = nn.LayerNorm(d_model)
            self.dropout1 = nn.Dropout(dropout)
            self.dropout2 = nn.Dropout(dropout)
            self.dropout3 = nn.Dropout(dropout)
    
        def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, 
                    tgt_key_padding_mask=None, memory_key_padding_mask=None):
            
            # Self-Attention
            tgt_attn, _ = self.self_attn(tgt, tgt, tgt,
                                         attn_mask=tgt_mask,
                                         key_padding_mask=tgt_key_padding_mask)
            tgt = tgt + self.dropout1(tgt_attn)
            tgt = self.norm1(tgt)
            
            # Encoder-Decoder Attention
            tgt_cross_attn, _ = self.multihead_attn(tgt, memory, memory,
                                                    attn_mask=memory_mask,
                                                    key_padding_mask=memory_key_padding_mask)
            tgt = tgt + self.dropout2(tgt_cross_attn)
            tgt = self.norm2(tgt)
            
            # MoE Layer
            tgt_moe, aux_loss = self.moe_layer(tgt)
            tgt = tgt + self.dropout3(tgt_moe)
            tgt = self.norm3(tgt)
            
            return tgt, aux_loss
    
    # --- 3. Full MoE Transformer Model ---
    
    class MoETransformer(nn.Module):
        """
        A full Encoder-Decoder Transformer model using our Custom MoE layers.
        """
        def __init__(self, vocab_size, d_model, nhead, num_encoder_layers, num_decoder_layers,
                     num_experts, d_ffn, top_k=2, router_type='topk', dropout=0.1):
            super().__init__()
            self.d_model = d_model
            
            self.embedding = nn.Embedding(vocab_size, d_model)
            self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
            self.pos_decoder = PositionalEncoding(d_model, dropout=dropout)
            
            encoder_layer = CustomEncoderLayer(d_model, nhead, num_experts, d_ffn, top_k, router_type, dropout)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)
            
            decoder_layer = CustomDecoderLayer(d_model, nhead, num_experts, d_ffn, top_k, router_type, dropout)
            self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
            
            self.fc_out = nn.Linear(d_model, vocab_size)
            
            self.router_type = router_type
            self.num_experts = num_experts
            
            self._reset_parameters()
    
        def _reset_parameters(self):
            for p in self.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
    
        def forward(self, src, tgt, src_pad_mask, tgt_pad_mask, tgt_mask):
            src_emb = self.pos_encoder(self.embedding(src) * math.sqrt(self.d_model))
            tgt_emb = self.pos_decoder(self.embedding(tgt) * math.sqrt(self.d_model))
            
            # We need to extract the aux_loss from each layer.
            # nn.TransformerEncoder/Decoder doesn't easily expose this.
            # For this demonstration, we'll manually iterate layers to get the loss.
            # In a real implementation, you'd rewrite nn.TransformerEncoder/Decoder.
            
            # --- Manual Encoder Forward ---
            memory = src_emb
            total_enc_aux_loss = torch.tensor(0.0, device=src.device)
            for mod in self.transformer_encoder.layers:
                memory, aux_loss = mod(memory, src_key_padding_mask=src_pad_mask)
                total_enc_aux_loss += aux_loss
    
            # --- Manual Decoder Forward ---
            output = tgt_emb
            total_dec_aux_loss = torch.tensor(0.0, device=tgt.device)
            for mod in self.transformer_decoder.layers:
                output, aux_loss = mod(output, memory, 
                                       tgt_mask=tgt_mask,
                                       tgt_key_padding_mask=tgt_pad_mask,
                                       memory_key_padding_mask=src_pad_mask)
                total_dec_aux_loss += aux_loss
                
            output = self.fc_out(output)
            total_aux_loss = total_enc_aux_loss + total_dec_aux_loss
            
            return output, total_aux_loss
        
        def get_expert_usage(self):
            """Helper to collect expert usage from all MoE layers."""
            usage_data = {}
            for i, mod in enumerate(self.transformer_encoder.layers):
                usage_data[f'enc_layer_{i}'] = mod.moe_layer.expert_usage.clone()
                mod.moe_layer.expert_usage.zero_() # Reset after collecting
                
            for i, mod in enumerate(self.transformer_decoder.layers):
                usage_data[f'dec_layer_{i}'] = mod.moe_layer.expert_usage.clone()
                mod.moe_layer.expert_usage.zero_() # Reset after collecting
            
            return usage_data
    
    # --- 4. Data, Training, and Visualization ---
    
    # (We will use T5 tokenizer for simplicity, as it's not the "from scratch" part)
    TOKENIZER_NAME = "google-t5/t5-base"
    MAX_LEN_SRC = 512
    MAX_LEN_TGT = 128
    PAD_IDX = 0
    
    class XSumDataset(Dataset):
        def __init__(self, dataset_split):
            self.dataset = dataset_split
            self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
            global PAD_IDX
            PAD_IDX = self.tokenizer.pad_token_id
    
        def __len__(self):
            return len(self.dataset)
    
        def __getitem__(self, idx):
            item = self.dataset[idx]
            src_text = item['document']
            tgt_text = item['summary']
            
            src_tokenized = self.tokenizer(src_text, max_length=MAX_LEN_SRC, padding='max_length', truncation=True, return_tensors='pt')
            tgt_tokenized = self.tokenizer(tgt_text, max_length=MAX_LEN_TGT, padding='max_length', truncation=True, return_tensors='pt')
            
            return {
                "src": src_tokenized['input_ids'].squeeze(),
                "src_mask": src_tokenized['attention_mask'].squeeze().bool(),
                "tgt": tgt_tokenized['input_ids'].squeeze(),
                "tgt_mask": tgt_tokenized['attention_mask'].squeeze().bool()
            }
    
    def create_transformer_masks(src_pad_mask, tgt_pad_mask, device):
        """Creates the masks needed by nn.Transformer."""
        # Invert padding masks: nn.Transformer wants True for padded tokens
        src_key_padding_mask = ~src_pad_mask
        tgt_key_padding_mask = ~tgt_pad_mask
        
        # Create target mask for decoder (subsequent mask)
        tgt_seq_len = tgt_pad_mask.shape[1]
        tgt_sub_mask = nn.Transformer.generate_square_subsequent_mask(tgt_seq_len).to(device)
        
        return src_key_padding_mask, tgt_key_padding_mask, tgt_sub_mask
    
    def train_one_epoch(model, dataloader, optimizer, criterion, device):
        model.train()
        total_main_loss = 0
        total_aux_loss = 0
        
        for i, batch in enumerate(dataloader):
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            src_pad_mask = batch['src_mask'].to(device)
            tgt_pad_mask = batch['tgt_mask'].to(device)
            
            # Create target for loss (shifted right)
            # tgt_input is all but last token, tgt_out is all but first
            tgt_input = tgt[:, :-1]
            tgt_out = tgt[:, 1:]
            tgt_pad_mask_input = tgt_pad_mask[:, :-1]
            tgt_pad_mask_out = tgt_pad_mask[:, 1:]
            
            src_key_pad_mask, tgt_key_pad_mask, tgt_sub_mask = create_transformer_masks(
                src_pad_mask, tgt_pad_mask_input, device
            )
            
            # Forward pass
            logits, aux_loss = model(
                src, 
                tgt_input, 
                src_key_pad_mask, 
                tgt_key_pad_mask, 
                tgt_sub_mask
            )
            
            # Calculate main loss
            # We only calculate loss on non-padded tokens
            optimizer.zero_grad()
            main_loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))
            
            # Total loss
            total_loss = main_loss + aux_loss
            
            total_loss.backward()
            optimizer.step()
            
            total_main_loss += main_loss.item()
            total_aux_loss += aux_loss.item()
            
            if i % 10 == 0: # Log every 10 steps
                print(f"  Step {i:03d}: Main Loss: {main_loss.item():.4f} | Aux Loss: {aux_loss.item():.4f}")
                # This is where you would call model.get_expert_usage() and log it
                
            if i >= 50: # Short epoch for demonstration
                print("--- Ending epoch early for demonstration ---")
                break
                
        return total_main_loss / (i+1), total_aux_loss / (i+1)
    
    def visualize_expert_usage(expert_usage_history):
        """
        Task 4: Visualize expert usage.
        This plots the total usage counts for each expert over time.
        """
        print("\n--- Task 4: Visualizing Expert Usage ---")
        
        if not expert_usage_history:
            print("No expert usage data collected.")
            return
    
        # Aggregate usage data across all layers and steps
        # This is a simple aggregation; a real one might be per-layer
        total_usage = torch.zeros_like(expert_usage_history[0]['enc_layer_0'])
        
        for usage_step in expert_usage_history:
            for usage in usage_step.values():
                total_usage += usage
                
        if torch.sum(total_usage) == 0:
            print("Expert usage was zero. Did the 'topk' model train?")
            return
    
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(total_usage)), total_usage.numpy())
        plt.title(f"Total Expert Usage (Router: {model_router_type})")
        plt.xlabel("Expert ID")
        plt.ylabel("Total Tokens Routed")
        plt.xticks(range(len(total_usage)))
        plt.tight_layout()
        
        # Save the plot
        plot_filename = f"expert_usage_{model_router_type}.png"
        plt.savefig(plot_filename)
        print(f"Saved expert usage visualization to {plot_filename}")
    
    # --- 5. Main Execution ---
    
    def main_from_scratch(router_type='topk'):
        """
        Main function to build, train, and run inference
        with the from-scratch MoE Transformer.
        """
        global model_router_type
        model_router_type = router_type
        print(f"\n--- Running MoE From Scratch with {router_type} router ---")
        
        # Hyperparameters (small for demonstration)
        VOCAB_SIZE = AutoTokenizer.from_pretrained(TOKENIZER_NAME).vocab_size
        D_MODEL = 128
        D_FFN = D_MODEL * 4
        NHEAD = 4
        NUM_ENCODER_LAYERS = 2
        NUM_DECODER_LAYERS = 2
        NUM_EXPERTS = 4
        TOP_K = 2
        DROPOUT = 0.1
        BATCH_SIZE = 4
        LEARNING_RATE = 1e-4
        NUM_EPOCHS = 1 # Increase for real training
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
    
        # --- 1. Load Dataset ---
        print("Loading dataset...")
        try:
            raw_dataset = load_dataset("EdinburghNLP/xsum", trust_remote_code=True, cache_dir="./.hf_cache")
            # Use small subsets for demonstration
            train_data = XSumDataset(raw_dataset['train'].select(range(1000)))
            # val_data = XSumDataset(raw_dataset['validation'].select(range(200)))
            train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
        except Exception as e:
            print(f"Failed to load dataset: {e}")
            return
    
        # --- 2. Build Model ---
        print("Building MoE Transformer...")
        model = MoETransformer(
            VOCAB_SIZE, D_MODEL, NHEAD,
            NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS,
            NUM_EXPERTS, D_FFN, TOP_K, router_type, DROPOUT
        ).to(device)
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
        
        expert_usage_history = []
    
        # --- 3. Train Model ---
        print("Starting training...")
        for epoch in range(NUM_EPOCHS):
            print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
            avg_main_loss, avg_aux_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            print(f"Epoch {epoch+1} Complete: Avg Main Loss: {avg_main_loss:.4f}, Avg Aux Loss: {avg_aux_loss:.4f}")
            
            # Collect expert usage data
            expert_usage_history.append(model.get_expert_usage())
        
        print("Training complete.")
    
        # --- 4. Run Inference ---
        print("\nRunning inference on one sample...")
        model.eval()
        try:
            sample = raw_dataset['test'][0]
            tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
            
            src_text = sample['document']
            src_tokenized = tokenizer(src_text, max_length=MAX_LEN_SRC, padding='max_length', truncation=True, return_tensors='pt')
            
            src_ids = src_tokenized['input_ids'].to(device)
            src_pad_mask = src_tokenized['attention_mask'].bool().to(device)
            src_key_pad_mask = ~src_pad_mask
            
            # Simple greedy decoding
            tgt_ids = [tokenizer.pad_token_id]
            max_gen_len = 60
            
            with torch.no_grad():
                # Encoder step
                src_emb = model.pos_encoder(model.embedding(src_ids) * math.sqrt(model.d_model))
                memory = src_emb
                for mod in model.transformer_encoder.layers:
                    memory, _ = mod(memory, src_key_padding_mask=src_key_pad_mask)
                
                # Decoder step (auto-regressive)
                for _ in range(max_gen_len):
                    tgt_tensor = torch.tensor([tgt_ids]).to(device)
                    tgt_pad_mask = torch.ones_like(tgt_tensor).bool().to(device)
                    tgt_key_pad_mask = ~tgt_pad_mask
                    tgt_sub_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tensor.size(1)).to(device)
                    
                    tgt_emb = model.pos_decoder(model.embedding(tgt_tensor) * math.sqrt(model.d_model))
                    
                    output = tgt_emb
                    for mod in model.transformer_decoder.layers:
                        output, _ = mod(output, memory,
                                        tgt_mask=tgt_sub_mask,
                                        tgt_key_padding_mask=tgt_key_pad_mask,
                                        memory_key_padding_mask=src_key_pad_mask)
                    
                    logits = model.fc_out(output)
                    next_token_id = logits[:, -1, :].argmax().item()
                    
                    if next_token_id == tokenizer.eos_token_id:
                        break
                    tgt_ids.append(next_token_id)
            
            generated_summary = tokenizer.decode(tgt_ids, skip_special_tokens=True)
            print(f"\nDOCUMENT:\n{sample['document'][:500]}...")
            print(f"REFERENCE SUMMARY:\n{sample['summary']}")
            print(f"GENERATED ({router_type}) SUMMARY:\n{generated_summary}")
    
        except Exception as e:
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
    
        # --- 5. Visualize Expert Usage ---
        visualize_expert_usage(expert_usage_history)
    
    if __name__ == "__main__":
        # Task 2.1, 1-3: Implement and train with two routing algorithms
        main_from_scratch(router_type='topk')
        main_from_scratch(router_type='hash')
    total_usage = torch.zeros_like(expert_usage_history[0]['enc_layer_0'])
    
    for usage_step in expert_usage_history:
        for usage in usage_step.values():
            total_usage += usage
            
    if torch.sum(total_usage) == 0:
        print("Expert usage was zero. Did the 'topk' model train?")
        return

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(total_usage)), total_usage.numpy())
    plt.title(f"Total Expert Usage (Router: {model_router_type})")
    plt.xlabel("Expert ID")
    plt.ylabel("Total Tokens Routed")
    plt.xticks(range(len(total_usage)))
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"expert_usage_{model_router_type}.png"
    plt.savefig(plot_filename)
    print(f"Saved expert usage visualization to {plot_filename}")

# --- 5. Main Execution ---

def main_from_scratch(router_type='topk'):
    """
    Main function to build, train, and run inference
    with the from-scratch MoE Transformer.
    """
    global model_router_type
    model_router_type = router_type
    print(f"\n--- Running MoE From Scratch with {router_type} router ---")
    
    # Hyperparameters (small for demonstration)
    VOCAB_SIZE = AutoTokenizer.from_pretrained(TOKENIZER_NAME).vocab_size
    D_MODEL = 128
    D_FFN = D_MODEL * 4
    NHEAD = 4
    NUM_ENCODER_LAYERS = 2
    NUM_DECODER_LAYERS = 2
    NUM_EXPERTS = 4
    TOP_K = 2
    DROPOUT = 0.1
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    NUM_EPOCHS = 1 # Increase for real training
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 1. Load Dataset ---
    print("Loading dataset...")
    try:
        raw_dataset = load_dataset("EdinburghNLP/xsum", trust_remote_code=True, cache_dir="./.hf_cache")
        # Use small subsets for demonstration
        train_data = XSumDataset(raw_dataset['train'].select(range(1000)))
        # val_data = XSumDataset(raw_dataset['validation'].select(range(200)))
        train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    # --- 2. Build Model ---
    print("Building MoE Transformer...")
    model = MoETransformer(
        VOCAB_SIZE, D_MODEL, NHEAD,
        NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS,
        NUM_EXPERTS, D_FFN, TOP_K, router_type, DROPOUT
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    
    expert_usage_history = []

    # --- 3. Train Model ---
    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        avg_main_loss, avg_aux_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Epoch {epoch+1} Complete: Avg Main Loss: {avg_main_loss:.4f}, Avg Aux Loss: {avg_aux_loss:.4f}")
        
        # Collect expert usage data
        expert_usage_history.append(model.get_expert_usage())
    
    print("Training complete.")

    # --- 4. Run Inference ---
    print("\nRunning inference on one sample...")
    model.eval()
    try:
        sample = raw_dataset['test'][0]
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
        
        src_text = sample['document']
        src_tokenized = tokenizer(src_text, max_length=MAX_LEN_SRC, padding='max_length', truncation=True, return_tensors='pt')
        
        src_ids = src_tokenized['input_ids'].to(device)
        src_pad_mask = src_tokenized['attention_mask'].bool().to(device)
        src_key_pad_mask = ~src_pad_mask
        
        # Simple greedy decoding
        tgt_ids = [tokenizer.pad_token_id]
        max_gen_len = 60
        
        with torch.no_grad():
            # Encoder step
            src_emb = model.pos_encoder(model.embedding(src_ids) * math.sqrt(model.d_model))
            memory = src_emb
            for mod in model.transformer_encoder.layers:
                memory, _ = mod(memory, src_key_padding_mask=src_key_pad_mask)
            
            # Decoder step (auto-regressive)
            for _ in range(max_gen_len):
                tgt_tensor = torch.tensor([tgt_ids]).to(device)
                tgt_pad_mask = torch.ones_like(tgt_tensor).bool().to(device)
                tgt_key_pad_mask = ~tgt_pad_mask
                tgt_sub_mask = nn.Transformer.generate_square_subsequent_mask(tgt_tensor.size(1)).to(device)
                
                tgt_emb = model.pos_decoder(model.embedding(tgt_tensor) * math.sqrt(model.d_model))
                
                output = tgt_emb
                for mod in model.transformer_decoder.layers:
                    output, _ = mod(output, memory,
                                    tgt_mask=tgt_sub_mask,
                                    tgt_key_padding_mask=tgt_key_pad_mask,
                                    memory_key_padding_mask=src_key_pad_mask)
                
                logits = model.fc_out(output)
                next_token_id = logits[:, -1, :].argmax().item()
                
                if next_token_id == tokenizer.eos_token_id:
                    break
                tgt_ids.append(next_token_id)
        
        generated_summary = tokenizer.decode(tgt_ids, skip_special_tokens=True)
        print(f"\nDOCUMENT:\n{sample['document'][:500]}...")
        print(f"REFERENCE SUMMARY:\n{sample['summary']}")
        print(f"GENERATED ({router_type}) SUMMARY:\n{generated_summary}")

    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()

    # --- 5. Visualize Expert Usage ---
    visualize_expert_usage(expert_usage_history)

if __name__ == "__main__":
    # Task 2.1, 1-3: Implement and train with two routing algorithms
    main_from_scratch(router_type='topk')
    main_from_scratch(router_type='hash')