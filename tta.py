import PILOT_lib
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import random
import numpy as np
import matplotlib.pyplot as plt

from prompt_ensemble import PromptLearner, AttributePromptHint
from utils import normalize, get_transform
from dataset import Dataset
from logger import get_logger
from tqdm import tqdm
from loss import FocalLoss, BinaryDiceLoss
from tabulate import tabulate
from transformers import CLIPTokenizer, CLIPModel
from torch.utils.data import Subset
from metrics import image_level_metrics, pixel_level_metrics
from scipy.ndimage import gaussian_filter

    
class TTADatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, base_dataset, selected_indices, pseudo_labels):

        self.base_dataset = base_dataset
        self.selected_indices = selected_indices
        self.pseudo_labels = pseudo_labels

    def __len__(self):
        return len(self.selected_indices)

    def __getitem__(self, idx):
        real_idx = self.selected_indices[idx]
        sample = self.base_dataset[real_idx]
        sample['pseudo_labels'] = torch.tensor(self.pseudo_labels[real_idx]).float()
        return sample


def create_tta_dataset_from_results(results, test_data, selection_count=None):

    pseudo_labels = {}
    
    for cls, cls_data in results.items():
        if 'indices' not in cls_data or 'pr_sp' not in cls_data:
            continue
        
        scores = np.array(cls_data['pr_sp'])
        indices = np.array(cls_data['indices'])
        
        if len(scores) == 0:
            continue
        s_min, s_max = np.percentile(scores, [5, 95])
        scores_norm = (scores - s_min) / (s_max - s_min + 1e-8)
        scores_norm = np.clip(scores_norm, 0, 1)
        
        for idx, score in zip(indices, scores_norm):
            pseudo_labels[int(idx)] = score
    anomaly_candidates = {idx: score for idx, score in pseudo_labels.items() if score > 0.5}
    normal_candidates  = {idx: score for idx, score in pseudo_labels.items() if score <= 0.5}
    
    if len(anomaly_candidates) == 0 or len(normal_candidates) == 0:
        selected_indices = pseudo_labels
    else:
        if selection_count is None:
            selection_count = round(min(len(anomaly_candidates), len(normal_candidates)) / 4)
    
        sorted_anomalies = sorted(anomaly_candidates.items(), key=lambda x: x[1], reverse=True)
        sorted_normals = sorted(normal_candidates.items(), key=lambda x: x[1])
    
        selected_indices = {}
        for i in range(selection_count):
            idx_anom, score_anom = sorted_anomalies[i]
            idx_norm, score_norm = sorted_normals[i]
            selected_indices[idx_anom] = score_anom
            selected_indices[idx_norm] = score_norm

    tta_dataset = TTADatasetWrapper(test_data, list(selected_indices.keys()), selected_indices)
    return tta_dataset




def compute_and_log_results(args, obj_list, results, logger):

    table_ls = []
    image_auroc_list = []
    image_ap_list = []
    pixel_auroc_list = []
    pixel_aupro_list = []
    
    for obj in obj_list:
        table = []
        table.append(obj)
        # Concatenate masks and anomaly maps for evaluation.
        results[obj]['imgs_masks'] = torch.cat(results[obj]['imgs_masks'])
        results[obj]['anomaly_maps'] = torch.cat(results[obj]['anomaly_maps']).detach().cpu().numpy()
        
        if args.metrics == 'image-level':
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            image_ap = image_level_metrics(results, obj, "image-ap")
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            table.append(str(np.round(image_ap * 100, decimals=1)))
            image_auroc_list.append(image_auroc)
            image_ap_list.append(image_ap) 
        elif args.metrics == 'pixel-level':
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro")
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            table.append(str(np.round(pixel_aupro * 100, decimals=1)))
            pixel_auroc_list.append(pixel_auroc)
            pixel_aupro_list.append(pixel_aupro)
        elif args.metrics == 'image-pixel-level':
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            image_ap = image_level_metrics(results, obj, "image-ap")
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro")
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            table.append(str(np.round(pixel_aupro * 100, decimals=1)))
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            table.append(str(np.round(image_ap * 100, decimals=1)))
            image_auroc_list.append(image_auroc)
            image_ap_list.append(image_ap) 
            pixel_auroc_list.append(pixel_auroc)
            pixel_aupro_list.append(pixel_aupro)
        table_ls.append(table)

    if args.metrics == 'image-level':
        table_ls.append([
            'mean', 
            str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
            str(np.round(np.mean(image_ap_list) * 100, decimals=1))
        ])
        table_str = tabulate(table_ls, headers=['objects', 'image_auroc', 'image_ap'], tablefmt="pipe")
    elif args.metrics == 'pixel-level':
        table_ls.append([
            'mean', 
            str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1)),
            str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1))
        ])
        table_str = tabulate(table_ls, headers=['objects', 'pixel_auroc', 'pixel_aupro'], tablefmt="pipe")
    elif args.metrics == 'image-pixel-level':
        table_ls.append([
            'mean', 
            str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1)),
            str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1)),
            str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
            str(np.round(np.mean(image_ap_list) * 100, decimals=1))
        ])
        table_str = tabulate(table_ls, headers=['objects', 'pixel_auroc', 'pixel_aupro', 'image_auroc', 'image_ap'], tablefmt="pipe")
    
    logger.info("\n%s", table_str)
    
    m_img_auroc = np.mean(image_auroc_list)
    m_img_ap    = np.mean(image_ap_list)
    overall_mean = float(np.mean([m_img_auroc, m_img_ap]))
    
    return overall_mean, table_str


def run_test_loop(args, model, prompt_learner, attribute_hint, device, obj_list, test_dataloader):
    
    results = {}
    metrics = {}
    for obj in obj_list:
        results[obj] = {}
        results[obj]['gt_sp'] = []
        results[obj]['pr_sp'] = []
        results[obj]['imgs_masks'] = []
        results[obj]['anomaly_maps'] = []
        results[obj]['indices'] = [] 
        metrics[obj] = {}
        metrics[obj]['pixel-auroc'] = 0
        metrics[obj]['pixel-aupro'] = 0
        metrics[obj]['image-auroc'] = 0
        metrics[obj]['image-ap'] = 0
        
    sample_counter = 0
    for idx, items in enumerate(tqdm(test_dataloader)):
        
        model.eval()
        prompt_learner.eval()
        attribute_hint.eval()
        
        image = items['img'].to(device)
        cls_name = items['cls_name']
        cls_id = items['cls_id']
        gt_mask = items['img_mask']
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
        results[cls_name[0]]['imgs_masks'].append(gt_mask)  # px
        results[cls_name[0]]['gt_sp'].extend(items['anomaly'].detach().cpu())
        results[cls_name[0]]['indices'].append(sample_counter)
        sample_counter += 1

            
        with torch.no_grad():
            image_features, patch_features = model.encode_image(image, args.features_list, DPAM_layer = 20)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True) # [8, 768]
                
        prompts, tokenized_prompts, compound_prompts_text = prompt_learner(image_features)
        text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
        text_features = torch.stack(torch.chunk(text_features, dim = 0, chunks = 2), dim = 1)
        text_features = text_features/text_features.norm(dim=-1, keepdim=True)

        text_features_w_hint = attribute_hint(image_features, text_features, iftrain = False)
        text_features_w_hint = text_features_w_hint/text_features_w_hint.norm(dim=-1, keepdim=True)
        
        text_probs = image_features.unsqueeze(1) @ text_features_w_hint.permute(0, 2, 1)
        text_probs = (text_probs/0.07).softmax(-1)
        text_probs = text_probs[:, 0, 1]

        anomaly_map_list = []
        for idx, patch_feature in enumerate(patch_features):
            if idx >= args.feature_map_layer[0]:
                patch_feature = patch_feature/ patch_feature.norm(dim = -1, keepdim = True)
                similarity = PILOT_lib.compute_similarity(patch_feature, text_features_w_hint)
                similarity_map = PILOT_lib.get_similarity_map(similarity[:, 1:, :], args.image_size)
                anomaly_map = (similarity_map[...,1] + 1 - similarity_map[...,0])/2.0
                anomaly_map_list.append(anomaly_map)

        anomaly_map = torch.stack(anomaly_map_list)
            
        anomaly_map = anomaly_map.sum(dim = 0)
        results[cls_name[0]]['pr_sp'].extend(text_probs.detach().cpu())
        
        anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma = args.sigma)) for   i in anomaly_map.detach().cpu()], dim = 0 )
        results[cls_name[0]]['anomaly_maps'].append(anomaly_map)

    return results

def run_training_loop(args, model, prompt_learner, attribute_hint, train_dataset, device):
    
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    learner_params_to_optimize = list(prompt_learner.parameters())
    learner_optimizer = torch.optim.Adam(
        params=learner_params_to_optimize,
        lr=args.learning_rate,
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8
    )    

    model.eval() 
    prompt_learner.train()
    attribute_hint.eval()
    
    image_loss_list = []
    total_loss_list = []
    
    progress_bar = tqdm(train_dataloader, desc="Training Batches", leave=False)

    for items in tqdm(progress_bar):
        image = items['img'].to(device)
        label = items['pseudo_labels'].to(device)
        image_features, patch_features = model.encode_image(image, args.features_list, DPAM_layer = 20)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        prompts, tokenized_prompts, compound_prompts_text = prompt_learner(image_features)
        text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
        text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        text_features_w_hint = attribute_hint(image_features, text_features, iftrain = True)
        text_features_w_hint = text_features_w_hint / text_features_w_hint.norm(dim=-1, keepdim=True)
        
        text_probs = image_features.unsqueeze(1) @ text_features_w_hint.permute(0, 2, 1)
        text_probs = text_probs[:, 0, :] / 0.07
        text_probs = torch.softmax(text_probs, dim=-1)
        

        image_loss = F.binary_cross_entropy(text_probs[:, 1] .squeeze(), label.float().to(device))
        image_loss_list.append(image_loss.item())
        
        loss = image_loss
        total_loss_list.append(loss.item())

        learner_optimizer.zero_grad()
        loss.backward()
        learner_optimizer.step()

    return prompt_learner




def TTA(args):
        
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    logger = get_logger(args.save_path, args.dataset)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ZSAD_parameters = {"PromptPool_size": args.pool_size,
                       "Prompt_length": args.n_ctx, "learnabel_text_embedding_depth": args.depth, 
                       "learnabel_text_embedding_length": args.t_n_ctx}
        
    model, _ = PILOT_lib.load("ViT-L/14@336px", device=device, design_details = ZSAD_parameters)
    model.visual.DAPM_replace(DPAM_layer = 20)
    
    checkpoint = torch.load(args.checkpoint_path)

    prompt_learner = PromptLearner(model.to("cpu"), ZSAD_parameters).to(device)
    attribute_hint = AttributePromptHint(model, ZSAD_parameters).to(device).to(device)
    prompt_learner.load_state_dict(checkpoint["prompt_learner_state_dict"])
    attribute_hint.load_state_dict(checkpoint["attribute_hint_state_dict"])
    model.load_state_dict(checkpoint['trainable_state_dict'], strict = False)
    model.to(device)
    for name, param in model.named_parameters():
        param.requires_grad = False

    model.eval()

    preprocess, target_transform = get_transform(args)
    test_data = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform, dataset_name = args.dataset)
    obj_list = test_data.obj_list

    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    
    best_score = 0.0    
    for epoch in range(args.TTA_epochs):

        results = run_test_loop(args, model, prompt_learner, attribute_hint, device, obj_list, test_dataloader)
        score, table_str = compute_and_log_results(args, obj_list, results, logger)
            
        if score > best_score:
            ckp_path = os.path.join(args.save_path, 'best_model.pth')
            trainable_state_dict = {
                k: v
                for k, v in model.state_dict().items()
                if v.requires_grad
            }
            torch.save({
                'epoch': epoch,
                'prompt_learner_state_dict': prompt_learner.state_dict(),
                'attribute_hint_state_dict': attribute_hint.state_dict(),
                'trainable_state_dict': trainable_state_dict,
            }, ckp_path)

            logger.info(f"[Epoch {epoch}] best overall mean = {score:.4f}, checkpoint saved: {ckp_path}")
        
        
        tta_dataset = create_tta_dataset_from_results(results, test_data)
        if len(tta_dataset) == 0:
            print("No more samples selected")
            break
        prompt_learner = run_training_loop(args, model, prompt_learner, attribute_hint, tta_dataset, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("PILOT", add_help=True)
    
    parser.add_argument("--checkpoint_path", type=str)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--save_path", type=str)

    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--metrics", type=str, default='image-level')
    parser.add_argument("--sigma", type=int, default=4)

    parser.add_argument("--pool_size", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--TTA_epochs", type=int, default=5)
    parser.add_argument("--pixel_reg", type=float, default=0.05)

    args = parser.parse_args()

    print(args)
    TTA(args)
