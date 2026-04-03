from all_process import text_to_text
import tiktoken
from gpt2_model import GPTModel
from gpt_download import download_and_load_gpt2
from load import load_weights_into_gpt
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.manual_seed(123)

model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

NEW_CONFIG = {"emb_dim": 768, "n_layers": 12, "n_heads": 12,"context_length": 1024,
              "qkv_bias": True, "drop_rate": 0.1, "vocab_size": 50257}

tokenizer = tiktoken.get_encoding("gpt2")
model = GPTModel(NEW_CONFIG)

settings, params = download_and_load_gpt2(model_size="124M", models_dir="gpt2")
load_weights_into_gpt(model, params)

model.eval()

text = "I am a postgraduate student and major in automation"
result = text_to_text(text, tokenizer, model, max_new_tokens=25, context_length=NEW_CONFIG["context_length"],
                      temperature=1.5, top_k=50, eos_id=None,device="cuda")
print(result)
print(device)










