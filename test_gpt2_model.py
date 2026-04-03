from all_process import text_to_text
from gpt2_model import GPTModel
import tiktoken
import torch

if __name__ == "__main__":
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")
    tokenizer = tiktoken.get_encoding("gpt2")
    text1 = " Every effort moves you"
    CFG = {"vocab_size": 50257,   # Vocabulary size
        "context_length": 256, # Shortened context length (orig: 1024)
        "emb_dim": 768,        # Embedding dimension
        "n_heads": 12,         # Number of attention heads
        "n_layers": 12,        # Number of layers
        "drop_rate": 0.1,      # Dropout rate
        "qkv_bias": False }
    model = GPTModel(CFG).to(device)
    result = text_to_text(text1, tokenizer, model, max_new_tokens=3, context_length=256, temperature=0.0, top_k=None, eos_id=None,device="cuda")
    print(result)
