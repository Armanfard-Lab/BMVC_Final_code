import os
from typing import Union, List
from pkg_resources import packaging
import torch
import numpy as np
from PILOT_lib.simple_tokenizer import SimpleTokenizer as _Tokenizer

from copy import deepcopy
import torch.nn as nn
import torch.nn.functional as F
import random
import math
from entmax import entmax15

_tokenizer = _Tokenizer()


def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:

    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result

def encode_text_with_prompt_ensemble(model, texts, device):
    prompt_normal = ['{}', 'flawless {}', 'perfect {}', 'unblemished {}', '{} without flaw', '{} without defect', '{} without damage']
    prompt_abnormal = ['damaged {}', 'broken {}', '{} with flaw', '{} with defect', '{} with damage']
    prompt_state = [prompt_normal, prompt_abnormal]
    prompt_templates = ['a bad photo of a {}.', 'a low resolution photo of the {}.', 'a bad photo of the {}.', 'a cropped photo of the {}.', 'a bright photo of a {}.', 'a dark photo of the {}.', 'a photo of my {}.', 'a photo of the cool {}.', 'a close-up photo of a {}.', 'a black and white photo of the {}.', 'a bright photo of the {}.', 'a cropped photo of a {}.', 'a jpeg corrupted photo of a {}.', 'a blurry photo of the {}.', 'a photo of the {}.', 'a good photo of the {}.', 'a photo of one {}.', 'a close-up photo of the {}.', 'a photo of a {}.', 'a low resolution photo of a {}.', 'a photo of a large {}.', 'a blurry photo of a {}.', 'a jpeg corrupted photo of the {}.', 'a good photo of a {}.', 'a photo of the small {}.', 'a photo of the large {}.', 'a black and white photo of a {}.', 'a dark photo of a {}.', 'a photo of a cool {}.', 'a photo of a small {}.', 'there is a {} in the scene.', 'there is the {} in the scene.', 'this is a {} in the scene.', 'this is the {} in the scene.', 'this is one {} in the scene.']

    text_features = []
    for i in range(len(prompt_state)):
        prompted_state = [state.format(texts[0]) for state in prompt_state[i]]
        prompted_sentence = []
        for s in prompted_state:
            for template in prompt_templates:
                prompted_sentence.append(template.format(s))
        prompted_sentence = tokenize(prompted_sentence)
        class_embeddings = model.encode_text(prompted_sentence.to(device))
        class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
        class_embedding = class_embeddings.mean(dim=0)
        class_embedding /= class_embedding.norm()
        text_features.append(class_embedding)

    text_features = torch.stack(text_features, dim=1).to(device).t()

    return text_features


def _get_clones(module, N):
    return nn.ModuleList([deepcopy(module) for i in range(N)])


class PoolKey(nn.Module):
    def __init__(self, design_details, embedding_dim):
        super().__init__()
        self.pool_size = design_details["PromptPool_size"]
        self.query_dim = embedding_dim
        self.key_dim = embedding_dim 
        self.head_dim = embedding_dim
        
        self.keys = nn.Parameter(torch.randn(self.pool_size, self.head_dim))
        
        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.attention_vector = nn.Parameter(torch.ones(self.head_dim))

        
    def forward(self, query_embedding):
        batch_size = query_embedding.size(0)
        Q = query_embedding.view(batch_size, self.head_dim)
        Q = F.normalize(Q, p=2, dim=-1)
        
        Q_modulated = Q * self.attention_vector 
        keys_norm = F.normalize(self.keys, p=2, dim=-1)
        scaling_factor = self.head_dim ** 0.5
        attn_scores = torch.matmul(Q_modulated, keys_norm.t()) / (scaling_factor * self.temperature)

        return attn_scores
        
    
class PromptLearner(nn.Module):
    def __init__(self, clip_model, design_details):
        super().__init__()
        classnames = ["object"]
        self.n_cls = len(classnames)
        self.n_ctx = design_details["Prompt_length"]
        self.text_encoder_n_ctx = design_details["learnabel_text_embedding_length"] 
        self.pool_size = design_details["PromptPool_size"]        

        dtype = clip_model.transformer.get_cast_dtype()
        self.ctx_dim = clip_model.ln_final.weight.shape[0]

        self.prompt_text_pos_pool = nn.ParameterList()
        self.prompt_text_neg_pool = nn.ParameterList()
        
        self.classnames = classnames

        self.state_normal_list = [
            "good {}",
        ]

        self.state_anomaly_list = [
            "damaged {}",
        ]
        
        self.normal_num = len(self.state_normal_list)
        self.anormaly_num = len(self.state_anomaly_list)

        for _ in range(self.pool_size):
            ctx_vectors_pos = torch.empty(self.n_cls, self.normal_num, self.n_ctx, self.ctx_dim, dtype=dtype)
            ctx_vectors_neg = torch.empty(self.n_cls, self.anormaly_num, self.n_ctx, self.ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors_pos, std=0.02)
            nn.init.normal_(ctx_vectors_neg, std=0.02)
            self.prompt_text_pos_pool.append(nn.Parameter(ctx_vectors_pos))
            self.prompt_text_neg_pool.append(nn.Parameter(ctx_vectors_neg))
            
        prompt_prefix_pos = " ".join(["X"] * self.n_ctx)
        prompt_prefix_neg = " ".join(["X"] * self.n_ctx)

        self.compound_prompts_depth = design_details["learnabel_text_embedding_depth"]
        self.compound_prompts_text = nn.ParameterList([nn.Parameter(torch.empty(self.text_encoder_n_ctx, self.ctx_dim))
                                                      for _ in range(self.compound_prompts_depth - 1)])
        
        for single_para in self.compound_prompts_text:
            nn.init.normal_(single_para, std=0.02)
        
        single_layer = nn.Linear(self.ctx_dim, 896)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        classnames = [name.replace("_", " ") for name in classnames]

        prompts_pos = [prompt_prefix_pos +  " " + template.format(name)+ "." for template in self.state_normal_list for name in classnames]
        prompts_neg = [prompt_prefix_neg +  " " + template.format(name)+ "." for template in self.state_anomaly_list for name in classnames]

        tokenized_prompts_pos = []
        tokenized_prompts_neg = []
        for p_pos in prompts_pos:
            tokenized_prompts_pos.append(tokenize(p_pos))
        for p_neg in prompts_neg:
            tokenized_prompts_neg.append(tokenize(p_neg))
        tokenized_prompts_pos = torch.cat(tokenized_prompts_pos)
        tokenized_prompts_neg = torch.cat(tokenized_prompts_neg)
        
        with torch.no_grad():
            embedding_pos = clip_model.token_embedding(tokenized_prompts_pos).type(dtype)
            embedding_neg = clip_model.token_embedding(tokenized_prompts_neg).type(dtype)
            n, l, d = embedding_pos.shape
            embedding_pos = embedding_pos.reshape(self.normal_num, self.n_cls, l, d).permute(1, 0, 2, 3)
            embedding_neg = embedding_neg.reshape(self.anormaly_num, self.n_cls, l, d).permute(1, 0, 2, 3)

        self.register_buffer("token_prefix_pos", embedding_pos[:, :, :1, :] )
        self.register_buffer("token_suffix_pos", embedding_pos[:, :,1 + self.n_ctx:, :])
        self.register_buffer("token_prefix_neg", embedding_neg[:,:, :1, :])
        self.register_buffer("token_suffix_neg", embedding_neg[:, :, 1 + self.n_ctx:, :])

        n, d = tokenized_prompts_pos.shape
        tokenized_prompts_pos = tokenized_prompts_pos.reshape(self.normal_num, self.n_cls, d).permute(1, 0, 2)
        n, d = tokenized_prompts_neg.shape
        tokenized_prompts_neg = tokenized_prompts_neg.reshape(self.anormaly_num, self.n_cls, d).permute(1, 0, 2)
        self.register_buffer("tokenized_prompts_pos", tokenized_prompts_pos)
        self.register_buffer("tokenized_prompts_neg", tokenized_prompts_neg)        
        
        self.pool_select_pos = PoolKey(design_details, self.ctx_dim)
        self.pool_select_neg = PoolKey(design_details, self.ctx_dim)

    def forward(self, image_features):
        
        batch_size = image_features.shape[0]

        n_weights = self.pool_select_pos(image_features)
        a_weights = self.pool_select_neg(image_features)

        prompt_text_pos_pool_tensor = torch.stack(list(self.prompt_text_pos_pool), dim=0)
        prompt_text_neg_pool_tensor = torch.stack(list(self.prompt_text_neg_pool), dim=0)
    
        attn_pos = n_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        prompts_pos_batch = (attn_pos * prompt_text_pos_pool_tensor).sum(dim=1)
        
        attn_neg = a_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        prompts_neg_batch = (attn_neg * prompt_text_neg_pool_tensor).sum(dim=1)
        
        prefix_pos = self.token_prefix_pos.unsqueeze(0)
        prefix_pos =  prefix_pos.expand(batch_size, -1, -1, -1, -1) 

        prefix_neg = self.token_prefix_neg.unsqueeze(0)
        prefix_neg =  prefix_neg.expand(batch_size, -1, -1, -1, -1) 

        suffix_pos = self.token_suffix_pos.unsqueeze(0)
        suffix_pos =  suffix_pos.expand(batch_size, -1, -1, -1, -1) 

        suffix_neg = self.token_suffix_neg.unsqueeze(0)
        suffix_neg =  suffix_neg.expand(batch_size, -1, -1, -1, -1) 

        prompts_pos = torch.cat(
            [
                prefix_pos,  # (n_cls, 1, dim)
                prompts_pos_batch,  # (n_cls, n_ctx, dim)
                suffix_pos,  # (n_cls, *, dim)
            ],
            dim=3,
        )

        prompts_neg = torch.cat(
            [
                prefix_neg,  # (n_cls, 1, dim)
                prompts_neg_batch,  # (n_cls, n_ctx, dim)
                suffix_neg,  # (n_cls, *, dim)
            ],
            dim=3,
        )
        
        _, _, _, l, d = prompts_pos.shape
        prompts_pos = prompts_pos.reshape(-1, l, d)
        _, _, _, l, d = prompts_neg.shape
        prompts_neg = prompts_neg.reshape(-1, l, d)
        prompts = torch.cat([prompts_pos, prompts_neg], dim=0)

        _, l, d = self.tokenized_prompts_pos.shape
        tokenized_prompts_pos = self.tokenized_prompts_pos.reshape(-1,  d)
        _, l, d = self.tokenized_prompts_neg.shape
        tokenized_prompts_neg = self.tokenized_prompts_neg.reshape(-1,  d)
        
        tokenized_prompts_pos = tokenized_prompts_pos.expand(batch_size, -1)  
        tokenized_prompts_neg = tokenized_prompts_neg.expand(batch_size, -1)  
        
        tokenized_prompts = torch.cat((tokenized_prompts_pos, tokenized_prompts_neg), dim = 0)

        return prompts, tokenized_prompts, self.compound_prompts_text
    


class AttributePromptHint(nn.Module):
    def __init__(self, clip_model, design_details):
        super().__init__()

        self.classnames = ["object"]
        self.n_cls = len(self.classnames)
        
        state_normal = [
            #"{}",
            #"undamaged {}",
            "normal {}",
            "flawless {}",
            "perfect {}",
            "unblemished {}",
            "{} without flaw",
            "{} without defect",
            "{} without damage",
        ]

        state_anomaly = [
            "damaged {}",
            #"flawed {}",
            "abnormal {}",
            "imperfect {}",
            "blemished {}",
            "{} with flaw",
            "{} with defect",
            "{} with damage"
        ]
        
        templates = [
            "a cropped photo of the {}",
            "a cropped photo of a {}",
            "a close-up photo of a {}",
            "a close-up photo of the {}",
            "a bright photo of a {}",
            "a bright photo of the {}",
            "a dark photo of the {}",
            "a dark photo of a {}",
            "a jpeg corrupted photo of a {}",
            "a jpeg corrupted photo of the {}",
            "a blurry photo of a {}",
            "a blurry photo of a {}",
            "a photo of a {}",
            "a photo of the {}",
            "a photo of a small {}",
            "a photo of the small {}",
            "a photo of a large {}",
            "a photo of the large {}",
            "a photo of the {} for visual inspection",
            "a photo of a {} for visual inspection",
            "a photo of the {} for anomaly detection", 
            "a photo of a {} for anomaly detection",
        ]
        
        inds_temp = [
            "a cropped industrial photo of the {}",
            "a cropped industrial photo of a {}",
            "a close-up industrial photo of a {}",
            "a close-up industrial photo of the {}",
            "a bright industrial photo of a {}",
            "a bright industrial photo of the {}",
            "a dark industrial photo of the {}",
            "a dark industrial photo of a {}",
            "a jpeg corrupted industrial photo of a {}",
            "a jpeg corrupted industrial photo of the {}",
            "a blurry industrial photo of the {}",
            "a blurry industrial photo of a {}",
            "an industrial photo of a {}",
            "an industrial photo of the {}",
            "an industrial photo of a small {}",
            "an industrial photo of the small {}",
            "an industrial photo of a large {}",
            "an industrial photo of the large {}",
            "an industrial photo of the {} for visual inspection",
            "an industrial photo of a {} for visual inspection",
            "an industrial photo of the {} for anomaly detection", 
            "an industrial photo of a {} for anomaly detection",
        ]
        
        med_temp = [
            "a radiograph of the {}",
            "a CT scan of a {}",
            "an MRI image of the {}",
            "a medical photo of a {}",
            "a diagnostic image of the {}",
            "a close-up scan of a {}",
            "an ultrasound image of a {}",
            "a cropped medical image of a {}",
            "a bright medical image of a {}",
            "a dark medical image of the {}",
            "a blurry medical image of a {}",
            "a photo of the {} used for diagnosis",
            "a detailed diagnostic image of a {}",
        ]
        
        normal_prompts = []
        anomaly_prompts = []
        classname = self.classnames[0]
        
        for state in state_normal:
            state_str = state.format(classname)
            for temp in templates:
                normal_prompts.append(temp.format(state_str))

        for state in state_anomaly:
            state_str = state.format(classname)
            for temp in templates:
                anomaly_prompts.append(temp.format(state_str))
        
        for state in state_normal:
            state_str = state.format(classname)
            for temp in inds_temp:
                normal_prompts.append(temp.format(state_str))
        for state in state_anomaly:
            state_str = state.format(classname)
            for temp in inds_temp:
                anomaly_prompts.append(temp.format(state_str))
        
        for state in state_normal:
            state_str = state.format(classname)
            for temp in med_temp:
                normal_prompts.append(temp.format(state_str))
        for state in state_anomaly:
            state_str = state.format(classname)
            for temp in med_temp:
                anomaly_prompts.append(temp.format(state_str))
        
        with torch.no_grad():
            normal_tokens = torch.cat([tokenize(p) for p in normal_prompts], dim=0)

            normal_embeddings = clip_model.encode_text(normal_tokens)
            normal_embeddings = normal_embeddings / normal_embeddings.norm(dim=-1, keepdim=True)

            anomaly_tokens = torch.cat([tokenize(p) for p in anomaly_prompts], dim=0)
            anomaly_embeddings = clip_model.encode_text(anomaly_tokens)
            anomaly_embeddings = anomaly_embeddings / anomaly_embeddings.norm(dim=-1, keepdim=True)

        self.register_buffer("embedding_normal", normal_embeddings)
        self.register_buffer("embedding_anomaly", anomaly_embeddings)
        
        self.ctx_dim = clip_model.ln_final.weight.shape[0]
        
        self.temperature_pos = nn.Parameter(torch.tensor(1.0))
        self.temperature_neg = nn.Parameter(torch.tensor(1.0))
        
        self.attention_vector_normal = nn.Parameter(torch.ones(self.ctx_dim))
        self.attention_vector_anomaly = nn.Parameter(torch.ones(self.ctx_dim))
        
        self.lambda_normal = nn.Parameter(torch.tensor(1.0))
        self.lambda_anomaly = nn.Parameter(torch.tensor(1.0))

    def _gumbel_noise(self, shape, eps=1e-10, device='cpu'):
        U = torch.rand(shape, device=device)
        return -torch.log(-torch.log(U + eps) + eps)
    
    def select_hint(self, image_features, hint_pool, temperature, attention_vector, iftrain):
        B, d = image_features.size()
        N = hint_pool.size(0)
        modulated_features = image_features * attention_vector  
        logits = torch.matmul(modulated_features, hint_pool.t()) / math.sqrt(d)
        
        if iftrain:
            gumbel = self._gumbel_noise(logits.shape, device=logits.device)
            logits_to_use = (logits + gumbel) / temperature
        else:
            logits_to_use = logits / temperature
        
        p = entmax15(logits_to_use, dim=-1) 
        aggregated_hint = p @ hint_pool  
        
        return aggregated_hint

    def projection_fusion(self, learnable, anchor, lambda_scale):

        dot = torch.sum(learnable * anchor, dim=-1, keepdim=True)
        projection = dot * anchor
        orthogonal_component = learnable - projection
        fused = anchor + lambda_scale * orthogonal_component
        

        return fused
    


    def forward(self, image_features, text_features, iftrain=True):
        hint_normal = self.select_hint(
            image_features, self.embedding_normal, 
            self.temperature_pos, self.attention_vector_normal,
            iftrain
        )
        hint_anomaly = self.select_hint(
            image_features, self.embedding_anomaly, 
            self.temperature_neg, self.attention_vector_anomaly,
            iftrain
        )
        
        text_normal = text_features[:, 0, :]  
        text_anomaly = text_features[:, 1, :] 

        fused_normal = self.projection_fusion(text_normal, hint_normal, self.lambda_normal)
        fused_anomaly= self.projection_fusion(text_anomaly, hint_anomaly, self.lambda_anomaly)
        
        fused_text_features = torch.stack([fused_normal, fused_anomaly], dim=1)
        
        return fused_text_features