# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from: https://github.com/facebookresearch/detr/blob/master/models/detr.py
# Modified by Jian Ding from: https://github.com/facebookresearch/MaskFormer/blob/main/mask_former/modeling/transformer/transformer_predictor.py
# Modified by Heeseong Shin from: https://github.com/dingjiansw101/ZegFormer/blob/main/mask_former/mask_former_model.py
import fvcore.nn.weight_init as weight_init
import torch

from torch import nn
from torch.nn import functional as F
from typing import Tuple

from einops import rearrange
from cat_seg.relevancy_aggregator import RelevancyAggregator
from detectron2.config import configurable
from detectron2.layers import Conv2d

from .model import Aggregator
from cat_seg.third_party import clip
from cat_seg.third_party import imagenet_templates

import numpy as np
import open_clip


class CATSegPredictor(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        train_class_json: str,
        test_class_json: str,
        clip_pretrained: str,
        prompt_ensemble_type: str,
        text_guidance_dim: int,
        text_guidance_proj_dim: int,
        appearance_guidance_dim: int,
        appearance_guidance_proj_dim: int,
        prompt_depth: int,
        prompt_length: int,
        decoder_dims: list,
        decoder_guidance_dims: list,
        decoder_guidance_proj_dims: list,
        num_heads: int,
        num_layers: tuple,
        hidden_dims: tuple,
        pooling_sizes: tuple,
        feature_resolution: tuple,
        window_sizes: tuple,
        attention_type: str,
        use_relevancy_head: bool = False,
        use_multi_scale_aggregation: bool = False,
        relevancy_temperature: float = 10.0,
        relevancy_negatives: Tuple[str, ...] = ("object", "things", "stuff", "texture"),
    ):
        """
        Args:
            use_relevancy_head: If True, skip the transformer Aggregator and predict
                eval_fine-style relevancy maps (positive vs negative text softmax per class).
        """
        super().__init__()
        
        import json
        # use class_texts in train_forward, and test_class_texts in test_forward
        with open(train_class_json, 'r') as f_in:
            self.class_texts = json.load(f_in)
        with open(test_class_json, 'r') as f_in:
            self.test_class_texts = json.load(f_in)
        assert self.class_texts != None
        if self.test_class_texts == None:
            self.test_class_texts = self.class_texts
        device = "cuda" if torch.cuda.is_available() else "cpu"
  
        self.tokenizer = None
        if clip_pretrained == "ViT-G" or clip_pretrained == "ViT-H":
            # for OpenCLIP models
            name, pretrain = ('ViT-H-14', 'laion2b_s32b_b79k') if clip_pretrained == 'ViT-H' else ('ViT-bigG-14', 'laion2b_s39b_b160k')
            clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
                name, 
                pretrained=pretrain, 
                device=device, 
                force_image_size=336,)
        
            self.tokenizer = open_clip.get_tokenizer(name)
        else:
            # for OpenAI models
            clip_model, clip_preprocess = clip.load(clip_pretrained, device=device, jit=False, prompt_depth=prompt_depth, prompt_length=prompt_length)
    
        self.prompt_ensemble_type = prompt_ensemble_type        

        if self.prompt_ensemble_type == "imagenet_select":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES_SELECT
        elif self.prompt_ensemble_type == "imagenet":
            prompt_templates = imagenet_templates.IMAGENET_TEMPLATES
        elif self.prompt_ensemble_type == "single":
            prompt_templates = ['A photo of a {} in the scene',]
        else:
            raise NotImplementedError
        
        self.prompt_templates = prompt_templates

        self.use_relevancy_head = use_relevancy_head
        self.use_multi_scale_aggregation = use_multi_scale_aggregation
        self.relevancy_temperature = relevancy_temperature
        self.relevancy_negatives = relevancy_negatives

        self.clip_model = clip_model.float()
        self.clip_preprocess = clip_preprocess

        if self.use_relevancy_head:
            self.text_features = None
            self.text_features_test = None
            self.transformer = None
            if self.use_multi_scale_aggregation:
                proj_dim = 768 if clip_pretrained == "ViT-B/16" else 1024
                self.relevancy_aggregator = RelevancyAggregator(proj_dim=proj_dim, out_ch=512)
        else:
            self.text_features = self.class_embeddings(self.class_texts, prompt_templates, clip_model).permute(1, 0, 2).float()
            self.text_features_test = self.class_embeddings(self.test_class_texts, prompt_templates, clip_model).permute(1, 0, 2).float()
            transformer = Aggregator(
                text_guidance_dim=text_guidance_dim,
                text_guidance_proj_dim=text_guidance_proj_dim,
                appearance_guidance_dim=appearance_guidance_dim,
                appearance_guidance_proj_dim=appearance_guidance_proj_dim,
                decoder_dims=decoder_dims,
                decoder_guidance_dims=decoder_guidance_dims,
                decoder_guidance_proj_dims=decoder_guidance_proj_dims,
                num_layers=num_layers,
                nheads=num_heads,
                hidden_dim=hidden_dims,
                pooling_size=pooling_sizes,
                feature_resolution=feature_resolution,
                window_size=window_sizes,
                attention_type=attention_type,
                prompt_channel=len(prompt_templates),
            )
            self.transformer = transformer

        self.tokens = None
        self.cache = None

    @classmethod
    def from_config(cls, cfg):#, in_channels, mask_classification):
        ret = {}

        ret["train_class_json"] = cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON
        ret["test_class_json"] = cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON
        ret["clip_pretrained"] = cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED
        ret["prompt_ensemble_type"] = cfg.MODEL.PROMPT_ENSEMBLE_TYPE

        # Aggregator parameters:
        ret["text_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_DIM
        ret["text_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_PROJ_DIM
        ret["appearance_guidance_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM
        ret["appearance_guidance_proj_dim"] = cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_PROJ_DIM

        ret["decoder_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_DIMS
        ret["decoder_guidance_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_DIMS
        ret["decoder_guidance_proj_dims"] = cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_PROJ_DIMS

        ret["prompt_depth"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_DEPTH
        ret["prompt_length"] = cfg.MODEL.SEM_SEG_HEAD.PROMPT_LENGTH

        ret["num_layers"] = cfg.MODEL.SEM_SEG_HEAD.NUM_LAYERS
        ret["num_heads"] = cfg.MODEL.SEM_SEG_HEAD.NUM_HEADS
        ret["hidden_dims"] = cfg.MODEL.SEM_SEG_HEAD.HIDDEN_DIMS
        ret["pooling_sizes"] = cfg.MODEL.SEM_SEG_HEAD.POOLING_SIZES
        ret["feature_resolution"] = cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION
        ret["window_sizes"] = cfg.MODEL.SEM_SEG_HEAD.WINDOW_SIZES
        ret["attention_type"] = cfg.MODEL.SEM_SEG_HEAD.ATTENTION_TYPE

        ret["use_relevancy_head"] = getattr(cfg.MODEL.SEM_SEG_HEAD, "USE_RELEVANCY_HEAD", False)
        ret["use_multi_scale_aggregation"] = getattr(cfg.MODEL.SEM_SEG_HEAD, "USE_MULTI_SCALE_AGGREGATION", False)
        ret["relevancy_temperature"] = getattr(cfg.MODEL.SEM_SEG_HEAD, "RELEVANCY_TEMPERATURE", 10.0)
        ret["relevancy_negatives"] = tuple(getattr(cfg.MODEL.SEM_SEG_HEAD, "RELEVANCY_NEGATIVES", ["object", "things", "stuff", "texture"]))

        return ret

    def _clip_device(self):
        return next(self.clip_model.parameters()).device

    def _encode_class_prompts(self, classnames):
        """Normalized text embeddings for class prompts (single template)."""
        texts = [self.prompt_templates[0].format(c) for c in classnames]
        if self.tokenizer is not None:
            tokens = self.tokenizer(texts)
        else:
            tokens = clip.tokenize(texts)
        tokens = tokens.to(self._clip_device())
        z = self.clip_model.encode_text(tokens)
        z = z / z.norm(dim=-1, keepdim=True)
        return z

    def _encode_negative_prompts(self):
        texts = list(self.relevancy_negatives)
        # print('negative texts', texts)
        if self.tokenizer is not None:
            tokens = self.tokenizer(texts)
        else:
            tokens = clip.tokenize(texts)
        tokens = tokens.to(self._clip_device())
        z = self.clip_model.encode_text(tokens)
        z = z / z.norm(dim=-1, keepdim=True)
        return z

    def _relevancy_positive_channel(self, output: torch.Tensor, positive_id: int, num_pos: int) -> torch.Tensor:
        """One class, eval_fine / LangSplat-style relevancy (positive softmax mass)."""
        n_neg = len(self.relevancy_negatives)
        positive_vals = output[:, positive_id : positive_id + 1]
        negative_vals = output[:, num_pos :]
        repeated_pos = positive_vals.repeat(1, n_neg)
        sims = torch.stack((repeated_pos, negative_vals), dim=-1)
        softmax = torch.softmax(self.relevancy_temperature * sims, dim=-1)
        best_id = softmax[..., 0].argmin(dim=1)
        gathered = torch.gather(
            softmax,
            1,
            best_id[..., None, None].expand(best_id.shape[0], n_neg, 2),
        )
        return gathered[:, 0, :]

    def forward_relevancy(self, x, prompt=None, gt_cls=None):
        """
        x: [B, 512, H, W] — CLIP patch grid (e.g. 24×24) or RelevancyAggregator output (e.g. 192×192).
        Per-location L2 norm along the feature dim (same idea as preprocess_agg / preprocess_fine).
        Returns dense relevancy logits: B × K × H × W.
        """
        classnames = self.class_texts if self.training else self.test_class_texts
        # print('classnames', classnames)
        if gt_cls is not None:
            classnames = [classnames[c] for c in gt_cls]

        pos_embeds = self._encode_class_prompts(classnames)
        neg_embeds = self._encode_negative_prompts()
        phrases = torch.cat([pos_embeds, neg_embeds], dim=0)
        num_pos = pos_embeds.shape[0]

        B, C, H, W = x.shape
        embed = rearrange(x, "b c h w -> (b h w) c")
        embed = embed / embed.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        p = phrases.to(embed.dtype)
        # print('p', p.shape) # [40, 512]
        output = embed @ p.t()
        # print('output_embed', output.shape) # [576, 40]

        scores = []
        for k in range(num_pos):
            rel2 = self._relevancy_positive_channel(output, k, num_pos)
            scores.append(rel2[:, 0])
        scores = torch.stack(scores, dim=1) # [576, 36]
        # print('scores', scores.shape) # [576, 36]
        scores = scores.view(B, H, W, num_pos).permute(0, 3, 1, 2)
        logits = torch.logit(scores.clamp(1e-6, 1.0 - 1e-6))
        # print('logits', logits.shape) # [1, 36, 24, 24]
        return logits

    def forward(self, x, vis_guidance, prompt=None, gt_cls=None):
        if self.use_relevancy_head:
            if self.use_multi_scale_aggregation:
                x_aggregated = self.relevancy_aggregator(x, vis_guidance) # [B, 512, 192, 192]
                return self.forward_relevancy(x_aggregated, prompt, gt_cls)
            return self.forward_relevancy(x, prompt, gt_cls)

        vis = [vis_guidance[k] for k in vis_guidance.keys()][::-1]
        text = self.class_texts if self.training else self.test_class_texts
        text = [text[c] for c in gt_cls] if gt_cls is not None else text
        text = self.get_text_embeds(text, self.prompt_templates, self.clip_model, prompt)

        text = text.repeat(x.shape[0], 1, 1, 1)
        out = self.transformer(x, text, vis)
        return out

    @torch.no_grad()
    def class_embeddings(self, classnames, templates, clip_model):
        zeroshot_weights = []
        for classname in classnames:
            if ', ' in classname:
                classname_splits = classname.split(', ')
                texts = []
                for template in templates:
                    for cls_split in classname_splits:
                        texts.append(template.format(cls_split))
            else:
                texts = [template.format(classname) for template in templates]  # format with class
            if self.tokenizer is not None:
                texts = self.tokenizer(texts).cuda()
            else: 
                texts = clip.tokenize(texts).cuda()
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            if len(templates) != class_embeddings.shape[0]:
                class_embeddings = class_embeddings.reshape(len(templates), -1, class_embeddings.shape[-1]).mean(dim=1)
                class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
        return zeroshot_weights
    
    def get_text_embeds(self, classnames, templates, clip_model, prompt=None):
        if self.cache is not None and not self.training:
            return self.cache
        
        if self.tokens is None or prompt is not None:
            tokens = []
            for classname in classnames:
                if ', ' in classname:
                    classname_splits = classname.split(', ')
                    texts = [template.format(classname_splits[0]) for template in templates]
                else:
                    texts = [template.format(classname) for template in templates]  # format with class
                if self.tokenizer is not None:
                    texts = self.tokenizer(texts).cuda()
                else: 
                    texts = clip.tokenize(texts).cuda()
                tokens.append(texts)
            tokens = torch.stack(tokens, dim=0).squeeze(1)
            if prompt is None:
                self.tokens = tokens
        elif self.tokens is not None and prompt is None:
            tokens = self.tokens

        class_embeddings = clip_model.encode_text(tokens, prompt)
        class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
        
        
        class_embeddings = class_embeddings.unsqueeze(1)
        
        if not self.training:
            self.cache = class_embeddings
            
        return class_embeddings