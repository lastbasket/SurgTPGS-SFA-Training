# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F
from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import ImageList
from detectron2.utils.memory import _ignore_torch_cuda_oom
import cv2
from einops import rearrange

@META_ARCH_REGISTRY.register()
class CATSeg(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        size_divisibility: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        clip_pixel_mean: Tuple[float],
        clip_pixel_std: Tuple[float],
        train_class_json: str,
        test_class_json: str,
        sliding_window: bool,
        clip_finetune: str,
        backbone_multiplier: float,
        clip_pretrained: str,
        use_relevancy_head: bool = False,
        use_multi_scale_aggregation: bool = False,
    ):
        """
        Args:
            sem_seg_head: a module that predicts semantic segmentation from backbone features
        """
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        if size_divisibility < 0:
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility

        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_mean", torch.Tensor(clip_pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_std", torch.Tensor(clip_pixel_std).view(-1, 1, 1), False)
        
        self.train_class_json = train_class_json
        self.test_class_json = test_class_json

        self.clip_finetune = clip_finetune
        for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
            if "transformer" in name:
                if clip_finetune == "prompt":
                    params.requires_grad = True if "prompt" in name else False
                elif clip_finetune == "attention":
                    if "attn" in name:
                        # QV fine-tuning for attention blocks
                        params.requires_grad = True if "q_proj" in name or "v_proj" in name else False
                    elif "position" in name:
                        params.requires_grad = True
                    else:
                        params.requires_grad = False
                elif clip_finetune == "full":
                    params.requires_grad = True
                else:
                    params.requires_grad = False
            else:
                params.requires_grad = False

        self.sliding_window = sliding_window
        self.use_relevancy_head = use_relevancy_head
        self.use_multi_scale_aggregation = use_multi_scale_aggregation
        self.clip_resolution = (384, 384) if clip_pretrained == "ViT-B/16" else (336, 336)

        self.proj_dim = 768 if clip_pretrained == "ViT-B/16" else 1024
        if not self.use_relevancy_head:
            self.upsample1 = nn.ConvTranspose2d(self.proj_dim, 256, kernel_size=2, stride=2)
            self.upsample2 = nn.ConvTranspose2d(self.proj_dim, 128, kernel_size=4, stride=4)
            self.layer_indexes = [3, 7] if clip_pretrained == "ViT-B/16" else [7, 15]
            self.layers = []
            for l in self.layer_indexes:
                self.sem_seg_head.predictor.clip_model.visual.transformer.resblocks[l].register_forward_hook(
                    lambda m, _, o: self.layers.append(o)
                )
        else:
            self.upsample1 = None
            self.upsample2 = None
            if self.use_multi_scale_aggregation:
                
                self.layer_indexes = [3, 7] if clip_pretrained == "ViT-B/16" else [7, 15]
                self.layers = []
                for l in self.layer_indexes:
                    self.sem_seg_head.predictor.clip_model.visual.transformer.resblocks[l].register_forward_hook(
                        lambda m, _, o: self.layers.append(o)
                    )
            else:
                self.layer_indexes = []
                self.layers = []


    @classmethod
    def from_config(cls, cfg):
        backbone = None
        sem_seg_head = build_sem_seg_head(cfg, None)
        
        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "clip_pixel_mean": cfg.MODEL.CLIP_PIXEL_MEAN,
            "clip_pixel_std": cfg.MODEL.CLIP_PIXEL_STD,
            "train_class_json": cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON,
            "test_class_json": cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON,
            "sliding_window": cfg.TEST.SLIDING_WINDOW,
            "clip_finetune": cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE,
            "backbone_multiplier": cfg.SOLVER.BACKBONE_MULTIPLIER,
            "clip_pretrained": cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED,
            "use_relevancy_head": getattr(cfg.MODEL.SEM_SEG_HEAD, "USE_RELEVANCY_HEAD", False),
            "use_multi_scale_aggregation": getattr(cfg.MODEL.SEM_SEG_HEAD, "USE_MULTI_SCALE_AGGREGATION", False),
        }

    @property
    def device(self):
        return self.pixel_mean.device
    
    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper`.
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:
                   * "image": Tensor, image in (C, H, W) format.
                   * "instances": per-region ground truth
                   * Other information that's included in the original dicts, such as:
                     "height", "width" (int): the output resolution of the model (may be different
                     from input resolution), used in inference.
        Returns:
            list[dict]:
                each dict has the results for one image. The dict contains the following keys:

                * "sem_seg":
                    A Tensor that represents the
                    per-pixel segmentation prediced by the head.
                    The prediction has shape KxHxW that represents the logits of
                    each class for each pixel.
        """
        
        images = [x["image"].to(self.device) for x in batched_inputs]
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)

        # print('images', images[0].shape, images[0].min(), images[0].max())
        clip_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images]
        # print('clip_images', clip_images[0].shape, clip_images[0].min(), clip_images[0].max())
        clip_images = ImageList.from_tensors(clip_images, self.size_divisibility)

        self.layers = []

        # print('clip_images.tensor', clip_images.tensor.shape) # [1, 3, 640, 1152] define by the config min_size and max_size
        # img_vis = clip_images.tensor[0, :3, :, :]
        # img_vis = (img_vis/img_vis.norm(dim=0, keepdim=True).clamp(min=1e-10)*255.0).to(torch.uint8)
        # cv2.imwrite('img_vis.png', cv2.cvtColor(img_vis.permute(1, 2, 0).cpu().numpy(), cv2.COLOR_RGB2BGR))
        
        clip_images_resized = F.interpolate(clip_images.tensor, size=self.clip_resolution, mode='bicubic', align_corners=False, )
        # print('clip_images_resized', clip_images_resized.shape) # [1, 3, 384, 384]
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images_resized, dense=True) # [1, 577, 512]


        if self.use_relevancy_head:
            if self.use_multi_scale_aggregation:
                
                image_features = clip_features[:, 1:, :]
                # CLIP ViT features for guidance
                res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24) #[2, 512, 24, 24]
                res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24) # [2, 768, 24, 24]
                res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24) # [2, 768, 24, 24]
                features = {'res5': res5, 'res4': res4, 'res3': res3,}
                outputs = self.sem_seg_head(clip_features, features)
            else:
                outputs = self.sem_seg_head(clip_features, None)
        else:
            image_features = clip_features[:, 1:, :]
            print(image_features.shape)

            # CLIP ViT features for guidance
            res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24) #[2, 512, 24, 24]
            res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24) # [2, 768, 24, 24]
            res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24) # [2, 768, 24, 24]
            # res3_vis = res3[0, :3, :, :]
            # res3_vis = (res3_vis/res3_vis.norm(dim=0, keepdim=True).clamp(min=1e-10)*255.0).to(torch.uint8)
            # res4_vis = res4[0, :3, :, :]
            # res4_vis = (res4_vis/res4_vis.norm(dim=0, keepdim=True).clamp(min=1e-10)*255.0).to(torch.uint8)
            # res5_vis = res5[0, :3, :, :]
            # res5_vis = (res5_vis/res5_vis.norm(dim=0, keepdim=True).clamp(min=1e-10)*255.0).to(torch.uint8)
            # print('res3_vis', res3_vis.shape, 'res4_vis', res4_vis.shape, 'res5_vis', res5_vis.shape)
            # cv2.imwrite('res3_vis.png', res3_vis.permute(1, 2, 0).cpu().numpy())
            # cv2.imwrite('res4_vis.png', res4_vis.permute(1, 2, 0).cpu().numpy())
            # cv2.imwrite('res5_vis.png', res5_vis.permute(1, 2, 0).cpu().numpy())
            res4 = self.upsample1(res4)
            res5 = self.upsample2(res5)
            features = {'res5': res5, 'res4': res4, 'res3': res3,}
            outputs = self.sem_seg_head(clip_features, features)
        if self.training:
            targets = torch.stack([x["sem_seg"].to(self.device) for x in batched_inputs], dim=0) # [B, H, W]
            outputs = F.interpolate(outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bicubic", align_corners=False)
            
            num_classes = outputs.shape[1]
            mask = targets != self.sem_seg_head.ignore_value

            outputs = outputs.permute(0,2,3,1) # [B, H, W, C]
            _targets = torch.zeros(outputs.shape, device=self.device)
            _onehot = F.one_hot(targets[mask], num_classes=num_classes).float() # [B, H, W, C]
            # print('_onehot', _onehot.shape)
            # print(outputs.shape)
            _targets[mask] = _onehot
            
            loss = F.binary_cross_entropy_with_logits(outputs, _targets)
            losses = {"loss_sem_seg" : loss}
            return losses

        else:
            outputs = outputs.sigmoid() # # [1, 36, 192, 192]
            
            image_size = clip_images.image_sizes[0]
            height = batched_inputs[0].get("height", image_size[0])
            width = batched_inputs[0].get("width", image_size[1])

            output = sem_seg_postprocess(outputs[0], image_size, height, width)
            # print("sem_seg output:", output.shape) # [36, h, w]
            processed_results = [{'sem_seg': output}]
            return processed_results


    @torch.no_grad()
    def inference_sliding_window(self, batched_inputs, kernel=384, overlap=0.333, out_res=[640, 640]):
        images = [x["image"].to(self.device, dtype=torch.float32) for x in batched_inputs]
        stride = int(kernel * (1 - overlap))
        unfold = nn.Unfold(kernel_size=kernel, stride=stride)
        fold = nn.Fold(out_res, kernel_size=kernel, stride=stride)

        image = F.interpolate(images[0].unsqueeze(0), size=out_res, mode='bicubic', align_corners=False).squeeze()
        image = rearrange(unfold(image), "(C H W) L-> L C H W", C=3, H=kernel)
        global_image = F.interpolate(images[0].unsqueeze(0), size=(kernel, kernel), mode='bicubic', align_corners=False)
        image = torch.cat((image, global_image), dim=0)

        images = (image - self.pixel_mean) / self.pixel_std
        clip_images = (image - self.clip_pixel_mean) / self.clip_pixel_std
        clip_images = F.interpolate(clip_images, size=self.clip_resolution, mode='bicubic', align_corners=False, )
        
        self.layers = []
        clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images, dense=True)
        if self.use_relevancy_head:
            outputs = self.sem_seg_head(clip_features, None)
        else:
            res3 = rearrange(clip_features[:, 1:, :], "B (H W) C -> B C H W", H=24)
            res4 = self.upsample1(rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24))
            res5 = self.upsample2(rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24))

            features = {'res5': res5, 'res4': res4, 'res3': res3,}
            outputs = self.sem_seg_head(clip_features, features)

        outputs = F.interpolate(outputs, size=kernel, mode="bicubic", align_corners=False)
        outputs = outputs.sigmoid()
        
        global_output = outputs[-1:]
        global_output = F.interpolate(global_output, size=out_res, mode='bicubic', align_corners=False,)
        outputs = outputs[:-1]
        outputs = fold(outputs.flatten(1).T) / fold(unfold(torch.ones([1] + out_res, device=self.device)))
        outputs = (outputs + global_output) / 2.

        height = batched_inputs[0].get("height", out_res[0])
        width = batched_inputs[0].get("width", out_res[1])
        output = sem_seg_postprocess(outputs[0], out_res, height, width)
        return [{'sem_seg': output}]
