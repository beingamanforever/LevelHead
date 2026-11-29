"""Seeing Straight, head-only reconstruction (the paper's fine-tuned encoder was not released).

Encoder: the CLIP ViT-L/14-336 image tower inside microsoft/Phi-3.5-vision-instruct, stock weights.
Crops: InternVL's official `dynamic_preprocess` (image_size 336, max_num 16, plus a thumbnail).
Pooling: the CLS token of each crop, averaged over all crops (paper sec. 3).
Head: the released english_12_class.pt / indic_12_class.pt, Dropout-Linear(1024,512)-GELU-Linear(512,12).
Which CLS (pre or post layernorm, last or penultimate layer) the head was trained on is not stated,
so logits of all three are cached; the variant is chosen on the 50-image en_12 split only.
"""
import os
import torch, torchvision.transforms as Tv
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import CLIPVisionConfig, CLIPVisionModel

# --- InternVL2 official preprocessing (https://huggingface.co/OpenGVLab/InternVL2-8B, "Quick Start") ---
def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf'); best_ratio = (1, 1); area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff; best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = set((i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]; target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = ((i % (target_width // image_size)) * image_size, (i // (target_width // image_size)) * image_size,
               ((i % (target_width // image_size)) + 1) * image_size, ((i // (target_width // image_size)) + 1) * image_size)
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images
# ---------------------------------------------------------------------------------------------------------


def load():
    REPO = "microsoft/Phi-3.5-vision-instruct"
    cfg = CLIPVisionConfig.from_pretrained("openai/clip-vit-large-patch14-336")
    enc = CLIPVisionModel(cfg)
    shard = load_file(hf_hub_download(REPO, "model-00001-of-00002.safetensors"))
    pre = "model.vision_embed_tokens.img_processor."
    want = enc.state_dict().keys()
    weights = {k[len(pre):]: v for k, v in shard.items() if k.startswith(pre)}
    if not set(want) & set(weights):
        weights = {k.removeprefix("vision_model."): v for k, v in weights.items()}
    enc.load_state_dict({k: v for k, v in weights.items() if k in want}, strict=True)
    enc = enc.half().cuda().eval()
    norm = Tv.Compose([Tv.ToTensor(), Tv.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
    heads = {}
    for lang in ("english", "indic"):
        sd = torch.load(f"{os.environ.get('ORB', 'orb')}/ss_weights/{lang}_12_class.pt", map_location="cpu")["classifier_state_dict"]
        h = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(1024, 512), torch.nn.GELU(), torch.nn.Linear(512, 12))
        h.load_state_dict(sd); heads[lang] = h.cuda().eval()
    return enc, heads, norm
