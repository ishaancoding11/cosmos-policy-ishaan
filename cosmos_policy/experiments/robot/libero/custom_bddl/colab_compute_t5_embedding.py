# Compute a Cosmos Policy T5 text embedding on Google Colab, for instructions that
# aren't already in nvidia/Cosmos-Policy-LIBERO-Predict2-2B's precomputed embeddings
# cache (libero_t5_embeddings.pkl).
#
# WHY THIS NEEDS COLAB (OR ANY MACHINE WITH >~50GB RAM):
# google-t5/t5-11b ships as a single legacy `pytorch_model.bin` (45GB fp32), not a
# sharded/safetensors checkpoint. `from_pretrained` must fully deserialize that one
# file into RAM before it can move anything to a GPU or cast it to a smaller dtype --
# there is no way to stream/shard-load it. A 23GB-RAM box (e.g. a local WSL2/Docker
# container) will reliably OOM. Colab's free tier (~12GB RAM) is even smaller and will
# also fail. You need a Colab Pro/Pro+ "High-RAM" runtime (~51GB system RAM).
#
# SETUP IN COLAB:
#   Runtime -> Change runtime type -> Hardware accelerator: GPU (T4/A100 all fine,
#   this only needs a GPU to hold ~22GB in bf16, not for speed)
#                                   -> Runtime shape: High-RAM
# Paste the cells below into separate Colab cells (each "# %%" marks a new cell).

# %% Cell 1: install/imports
# Colab's preinstalled torch/transformers are normally sufficient; uncomment if you
# hit import errors.
# !pip install -q transformers torch huggingface_hub

import pickle

import torch
from huggingface_hub import hf_hub_download, login
from transformers import T5EncoderModel, T5TokenizerFast

# %% Cell 2: authenticate
# nvidia/Cosmos-Policy-LIBERO-Predict2-2B is a gated repo -- you need a HF token with
# access to it (the same one you use inside the Docker container).
login()  # paste your HF token when prompted

# %% Cell 3: download the official embeddings cache to extend
base_cache_path = hf_hub_download("nvidia/Cosmos-Policy-LIBERO-Predict2-2B", "libero_t5_embeddings.pkl")
with open(base_cache_path, "rb") as f:
    cache = pickle.load(f)
print(f"Loaded base cache with {len(cache)} existing phrases")

# %% Cell 4: load T5-11B (this is the ~45GB-RAM-peak step; give it a few minutes)
# google-t5/t5-11b is public, no auth needed for this one.
tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-11b")
text_encoder = T5EncoderModel.from_pretrained("google-t5/t5-11b").to("cuda")
text_encoder.eval()
print("T5-11B loaded")


# %% Cell 5: encode -- mirrors CosmosT5TextEncoder.encode_prompts exactly
# (cosmos_policy/_src/predict2/inference/get_t5_emb.py), so the result is
# byte-for-byte what the real eval pipeline would have computed.
@torch.inference_mode()
def encode_prompt(prompt: str, max_length: int = 512) -> torch.Tensor:
    batch = tokenizer.batch_encode_plus(
        [prompt],
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_length=True,
        return_offsets_mapping=False,
    )
    input_ids = batch.input_ids.to("cuda")
    attn_mask = batch.attention_mask.to("cuda")

    outputs = text_encoder(input_ids=input_ids, attention_mask=attn_mask)
    encoded_text = outputs.last_hidden_state

    length = attn_mask.sum(dim=1).cpu()[0]
    encoded_text[0][length:] = 0

    # The official cache stores bfloat16 (the eval pipeline casts to bf16 right before
    # use regardless, so this cast is for file-size/consistency, not correctness).
    return encoded_text.to(torch.bfloat16).cpu()


# %% Cell 6: add your custom instruction(s) and save
custom_phrases = [
    "pick up the pipette and place it in the beaker",
    # add more instructions here as you build out the chem lab task set
]

for phrase in custom_phrases:
    print("Embedding:", phrase)
    cache[phrase] = encode_prompt(phrase)

out_path = "/content/libero_t5_embeddings_with_custom.pkl"
with open(out_path, "wb") as f:
    pickle.dump(cache, f)
print(f"Saved {len(cache)} total phrases to {out_path}")

# %% Cell 7: download the result to your local machine
from google.colab import files  # noqa: E402

files.download(out_path)
