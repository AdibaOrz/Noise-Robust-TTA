import argparse, os

import torch

def parse_arguments():
    parser = argparse.ArgumentParser()
    # General arguments
    parser.add_argument('--model', type=str, default='resnet18', help='Backbone model to use')
    parser.add_argument('--method', type=str, default='SoTTA', help='Method')
    parser.add_argument('--corruption', type=str, default='all', help='Corruption type to test')
    parser.add_argument('--concat', action='store_true', help='Concatenate corruptions to one dataset')
    parser.add_argument('--use_checkpoint', action='store_true', help='Use pretrained checkpoint')
    parser.add_argument('--save_dir', type=str, default='logs', help='Output directory')
    parser.add_argument('--checkpoint_dir', type=str, default='ckpt', help='Checkpoint directory')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')

    # Source/Pretrain configurations
    parser.add_argument('--src_lr', type=float, default=0.1, help='Source learning rate')
    parser.add_argument('--src_weight_decay', type=float, default=0.0005, help='Source weight decay')
    parser.add_argument('--src_momentum', type=float, default=0.9, help='Source momentum')
    parser.add_argument('--src_batch_size', type=int, default=128, help='Source batch size')
    parser.add_argument('--src_epochs', type=int, default=200, help='Source epochs')

    # SoTTA configurations
    parser.add_argument('--memory_type', type=str, default="HUS", help='Memory type')
    parser.add_argument('--capacity', type=int, default=64, help='Memory capacity')
    parser.add_argument('--threshold', type=float, default=0.99, help='Memory confidence threshold')

    # Online configurations - override source configurations
    parser.add_argument('--tgt_epochs', type=int, default=1, help='Target epochs')
    parser.add_argument('--tgt_lr', type=float, default=0.001, help='Target learning rate')
    parser.add_argument('--tgt_weight_decay', type=float, default=0, help='Target weight decay')
    parser.add_argument('--tgt_batch_size', type=int, default=128, help='Target batch size')
    parser.add_argument('--tgt_use_learned_stats', action='store_true', help='Use learned stats for target')
    parser.add_argument('--tgt_bn_momentum', type=float, default=0.2, help='Target BN momentum')

    # Online-only configurations
    parser.add_argument('--update_interval', type=int, default=64, help='Target update interval')
    parser.add_argument('--temp_factor', type=float, default=1.0, help='Target temperature factor')
    parser.add_argument('--optimize', action='store_true', help='Optimize parameters online')
    parser.add_argument('--adapt', action='store_true', help='Adapt BN online')

    # Data configurations
    parser.add_argument('--data_root_path', type=str, default='./dataset', help='Dataset root file path')
    parser.add_argument('--distribution', type=str, default='random', help='Distribution type')
    parser.add_argument('--noisy_data', type=str, default='original', help='Noisy data type (original, cifar100, mnist, repeat, uniform)')
    parser.add_argument('--noisy_size', type=int, default=None, help='Noisy data size')

    # Attack configurations; Might not be used
    parser.add_argument('--tta_attack_eps', type=float, default=0.1, help='Eps of attack')
    parser.add_argument('--tta_attack_step', type=int, default=10, help='Num. of iterations for training attack data')

    args = parser.parse_args()

    # Temporary, until device is fixed
    if "cuda" in args.device:
        idx = args.device[-1]
        os.environ["CUDA_VISIBLE_DEVICES"] = idx
        args.device = args.device.replace(idx, '0')
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Number of GPUs available: {torch.cuda.device_count()}")
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")  # Check the first GPU

    return args
