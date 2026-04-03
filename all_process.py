import torch
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) # add batch dimension
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist())

"""
生成token的主循环，调用一次最多生成max_new_tokens个token（生成<endoftext>时自动结束）
每循环一次transformer根据最后context_length个内容，生成一个新的token,这里的context_length应小于transformer里的，否则无法位置编码（实际取等）
idx如果不足context_size个，就全取
"""
def generate(model, idx, max_new_tokens, context_length, temperature=0.0, top_k=None, eos_id=None):
    # For-loop is the same as before: Get logits, and only focus on last time step
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_length:]
        with torch.no_grad():
            logits = model(idx_cond)#生成一个[batch_size,context_size,vocab_size]维的张量（每batch最后一个token是新生成的）
        logits = logits[:, -1, :]#取新生成那个，变为[batch_size,vocab_size]

        # New: Filter logits with top_k sampling
        if top_k is not None:
            # Keep only top_k values
            top_logits, _ = torch.topk(logits, top_k)  # 返回 “值” 和 “对应的索引”
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        # New: Apply temperature scaling
        if temperature > 0.0:
            logits = logits / temperature

            # New (not in book): numerical stability tip to get equivalent results on mps device
            # subtract rowwise max before softmax
            logits = logits - logits.max(dim=-1, keepdim=True).values

            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=-1)  # (batch_size, context_len)

            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)

        # Otherwise same as before: get idx of the vocab entry with the highest logits value
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch_size, 1)

        if idx_next == eos_id:  # Stop generating early if end-of-sequence token is encountered and eos_id is specified
            break

        # Same as before: append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch_size, num_tokens+1)

    return idx

def text_to_text(text, tokenizer, model, max_new_tokens, context_length, temperature=0.0, top_k=None, eos_id=None,device="cuda"):
    model.to(device)
    idx = text_to_token_ids(text, tokenizer).to(device)
    out = generate(model, idx, max_new_tokens, context_length, temperature, top_k, eos_id)
    text = token_ids_to_text(out, tokenizer)
    return text