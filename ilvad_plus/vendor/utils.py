import os
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, LlavaNextProcessor, LlavaNextForConditionalGeneration

def get_model(model_path, device, attn_implementation="eager"):
    is_cuda = str(device).startswith("cuda")
    model_kwargs = {
        "torch_dtype": torch.float16 if is_cuda else torch.float32,
        "attn_implementation": attn_implementation,
        "low_cpu_mem_usage": True,
    }
    if "llava-v1.6" in model_path or "llava-next" in model_path:
        processor = LlavaNextProcessor.from_pretrained(model_path)
        model = LlavaNextForConditionalGeneration.from_pretrained(model_path, **model_kwargs)
        if is_cuda and os.environ.get("DISABLE_TORCH_COMPILE", "0") != "1":
            model = torch.compile(model)  # 需 PyTorch 2.0+
        conversation = [
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions."
                }]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "{question}"},
                    {"type": "image"},
                ],
            },
        ]
        template = processor.apply_chat_template(conversation, add_generation_prompt=True)
        ans_start = "ASSISTANT:" if "llava-v1.6" in model_path else "assistant"
        num_img_tokens = None   # TODO: get the num_img_tokens and image_start for the template
        image_token_id = model.config.image_token_index
    else:
        processor = AutoProcessor.from_pretrained(model_path)
        model = LlavaForConditionalGeneration.from_pretrained(model_path, **model_kwargs)
        if is_cuda and os.environ.get("DISABLE_TORCH_COMPILE", "0") != "1":
            model = torch.compile(model)  # 需 PyTorch 2.0+
        conversation = [
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": "A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions."
                }]
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "{question}"},
                ],
            },
        ]
        if getattr(processor, "chat_template", None) is not None:
            template = processor.apply_chat_template(conversation, add_generation_prompt=True)
        else:
            template = "USER: <image>\n{question}\nASSISTANT:"
        ans_start = "ASSISTANT:"
        vision_cfg = getattr(model.config, "vision_config", None)
        if vision_cfg is not None and hasattr(vision_cfg, "image_size") and hasattr(vision_cfg, "patch_size"):
            num_patches = (vision_cfg.image_size // vision_cfg.patch_size) ** 2
            if getattr(model.config, "vision_feature_select_strategy", "default") == "full":
                num_patches += 1
            num_img_tokens = num_patches
        else:
            num_img_tokens = 576
        image_token_id = model.config.image_token_index
    model.to(device)
    return processor, model, template, ans_start, num_img_tokens, image_token_id

def get_layers(model):
    
    if hasattr(model, "_orig_mod"):
        model = model._orig_mod
    if hasattr(model, "language_model"):
        return model.language_model.model.layers
    else:
        return model.model.layers
