import PILOT_lib
import torch
import argparse
import torch.nn.functional as F
from prompt_ensemble import PromptLearner, AttributePromptHint
from loss import FocalLoss, BinaryDiceLoss
from utils import normalize
from dataset import Dataset
from logger import get_logger, save_args_to_file
from tqdm import tqdm
import numpy as np
import os
import random
from utils import get_transform

import copy  # Needed for copying Wo_0
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_auc_score, average_precision_score


def train(args):

    logger = get_logger(args.save_path, args.dataset)
    save_args_to_file(args)

    preprocess, target_transform = get_transform(args)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    ZSAD_parameters = {"PromptPool_size": args.pool_size,
                       "Prompt_length": args.n_ctx, "learnabel_text_embedding_depth": args.depth, 
                       "learnabel_text_embedding_length": args.t_n_ctx}
        
    model, _ = PILOT_lib.load("ViT-L/14@336px", device=device, design_details = ZSAD_parameters)
    model.visual.DAPM_replace(DPAM_layer = 20)
    
    train_data = Dataset(root=args.train_data_path, transform=preprocess, target_transform=target_transform, dataset_name = args.dataset)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, drop_last=True)

    prompt_learner = PromptLearner(model.to("cpu"), ZSAD_parameters).to(device)
    attribute_hint = AttributePromptHint(model, ZSAD_parameters).to(device)

    learner_params_to_optimize = list(prompt_learner.parameters()) + list(attribute_hint.parameters())
    
    learner_optimizer = torch.optim.Adam(
        params=learner_params_to_optimize,
        lr=args.learning_rate,            
        weight_decay=1e-4,    
        betas=(0.9, 0.999),    
        eps=1e-8               
    )
    
    if args.pretrain_load:
        print("Loading pretrained model...")
        checkpoint = torch.load(args.pretrain_load, map_location=device)
        model.load_state_dict(checkpoint['trainable_state_dict'], strict = False)
        print("Model loaded successfully!")
    else:
        print("Do not use pretrained weights")
    
    model.to(device)
    model.eval()
    
    for name, param in model.named_parameters():
        if name != "visual.proj":
            param.requires_grad = False
    assert model.visual.proj.requires_grad is True
    
    Wo_0 = copy.deepcopy(model.visual.proj.data).to(device)
    last_projector_to_optimize = [model.visual.proj]
    last_projector_optimizer = torch.optim.Adam(
        params=last_projector_to_optimize,
        lr=args.visual_lr,
        weight_decay=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8
    )    
    
    for epoch in tqdm(range(args.epoch)):
        
        model.eval()
        prompt_learner.train()
        attribute_hint.train()

        loss_list = []
        image_loss_list = []
        reg_loss_list = []
        
        all_train_preds = []
        all_train_labels = []

        for items in tqdm(train_dataloader):
            
            image = items['img'].to(device)
            label =  items['anomaly']

            gt = items['img_mask'].squeeze().to(device)
            gt[gt > 0.5] = 1
            gt[gt <= 0.5] = 0
            
            image_features, patch_features = model.encode_image(image, args.features_list, DPAM_layer = 20)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True) # [8, 768]
            
            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(image_features)
            text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
            text_features = torch.stack(torch.chunk(text_features, dim = 0, chunks = 2), dim = 1)
            text_features = text_features/text_features.norm(dim=-1, keepdim=True)

            text_features_w_hint = attribute_hint(image_features, text_features, iftrain = True)
            text_features_w_hint = text_features_w_hint/text_features_w_hint.norm(dim=-1, keepdim=True)

            text_probs = image_features.unsqueeze(1) @ text_features_w_hint.permute(0, 2, 1)
            text_probs = text_probs[:, 0, :] / 0.07
            image_loss = F.cross_entropy(text_probs.squeeze(), label.long().cuda())
            
            image_loss_list.append(image_loss.item())
            
            train_preds = torch.argmax(text_probs, dim=1)
            all_train_preds.extend(train_preds.detach().cpu().numpy())
            all_train_labels.extend(label.detach().cpu().numpy())
            
            similarity_map_list = []
            for idx, patch_feature in enumerate(patch_features):
                if idx >= args.feature_map_layer[0]:
                    patch_feature = patch_feature/ patch_feature.norm(dim = -1, keepdim = True)
                    similarity = PILOT_lib.compute_similarity(patch_feature, text_features_w_hint)                    
                    similarity_map = PILOT_lib.get_similarity_map(similarity[:, 1:, :], args.image_size).permute(0, 3, 1, 2)
                    similarity_map_list.append(similarity_map)

            loss = 0
            for i in range(len(similarity_map_list)):
                loss += loss_focal(similarity_map_list[i], gt)
                loss += loss_dice(similarity_map_list[i][:, 1, :, :], gt)
                loss += loss_dice(similarity_map_list[i][:, 0, :, :], 1-gt)
            
            Wo = model.visual.proj
            loss_reg = torch.norm(Wo - Wo_0, p='fro') ** 2
            
            total_loss = args.pix_reg * loss + image_loss + loss_reg

            learner_optimizer.zero_grad()
            last_projector_optimizer.zero_grad()
            total_loss.backward()                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  
            learner_optimizer.step()
            last_projector_optimizer.step()
            loss_list.append(loss.item())
            reg_loss_list.append(loss_reg.item()) 

        if (epoch + 1) % args.print_freq == 0:
            logger.info(
                f'Epoch [{epoch + 1}/{args.epoch}]\n'
                f'Training - Total Loss: {np.mean(loss_list):.4f}, '
                f'Image Loss: {np.mean(image_loss_list):.4f}, '
                f'Regularization Loss: {np.mean(reg_loss_list):.4f}\n'
            )

        if (epoch + 1) % args.save_freq == 0:
            ckp_path = os.path.join(args.save_path, f'epoch_{epoch + 1}.pth')
            trainable_state_dict = {k: v for k, v in model.state_dict().items() if v.requires_grad}

            torch.save({
                'epoch': epoch + 1,
                'prompt_learner_state_dict': prompt_learner.state_dict(),
                'attribute_hint_state_dict': attribute_hint.state_dict(),
                'learner_optimizer_state_dict': learner_optimizer.state_dict(),
                'trainable_state_dict': trainable_state_dict,
                'Wo_0': Wo_0,
            }, ckp_path)
            logger.info(f"Saved checkpoint: {ckp_path}")



    
if __name__ == '__main__':
    parser = argparse.ArgumentParser("PILOT", add_help=True)
    parser.add_argument("--train_data_path", type=str)
    parser.add_argument("--dataset", type=str)
    
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=8)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])

    parser.add_argument("--epoch", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--visual_lr", type=float, default=1e-6)

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--print_freq", type=int, default=1)
    parser.add_argument("--save_freq", type=int, default=1)
    
    parser.add_argument("--pool_size", type=int, default=5)
    parser.add_argument("--save_path", type=str)
    
    parser.add_argument("--pretrain_load", type=str, default='')

    args = parser.parse_args()
    train(args)
