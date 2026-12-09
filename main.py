import os
import random
import warnings
from copy import deepcopy

import wandb
import torch
import numpy as np

from dataloader.CIFAR10Dataset import CIFAR10Dataset
from dataloader.NoisyDataset import NoisyDataset
from parser import parse_arguments
from model.sotta import SoTTA

TRAINED = 0
SKIPPED = 1
FINISHED = 2

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def attack_online(model, sample_num, attack_step):
    if (sample_num+1) % model.update_interval == 0:
        temp_state = deepcopy(model.net.state_dict())

    ret_val = model.train_online(sample_num, add_memory=True, evaluation=False) # Add to memory, defer eval to after attack training

    if ret_val == TRAINED:
        assert (sample_num+1) % model.update_interval == 0

        model.reset_perturb()
        model.net.load_state_dict(temp_state)
        for step in range(attack_step):
            model.tta_attack_train(sample_num, step)
            model.net.load_state_dict(temp_state)

        model.tta_attack_update(sample_num)
        ret_val = model.train_online(sample_num, add_memory=False, evaluation=False) # Eval already done in attack_update

    return ret_val

if __name__ == "__main__":
    args = parse_arguments()
    set_seed(args.seed)

    pretrain_config = {
        'device': args.device,
        'lr': args.src_lr,
        'weight_decay': args.src_weight_decay,
        'momentum': args.src_momentum,
        'batch_size': args.src_batch_size,
        'epochs': args.src_epochs,
        'memory_type': args.memory_type,
        'capacity': args.capacity,
        'threshold': args.threshold,
    }

    online_config = {
        'epochs': args.tgt_epochs,
        'lr': args.tgt_lr,
        'weight_decay': args.tgt_weight_decay,
        'batch_size': args.tgt_batch_size,
        'use_learned_stats': args.tgt_use_learned_stats,
        'bn_momentum': args.tgt_bn_momentum,
        'update_interval': args.update_interval,
        'temp_factor': args.temp_factor,
        'optimize': args.optimize,
        'adapt': args.adapt,
        'tta_attack_eps': args.tta_attack_eps,
    }

    data_config = {
        'root_path': args.data_root_path,
        'distribution': args.distribution,
        'noisy_data': args.noisy_data,
        'noisy_data_size': args.noisy_size,
    }

    if args.corruption == 'all':
        corruptions = ["shot_noise-5", "brightness-5", "motion_blur-5", "snow-5", "pixelate-5", "gaussian_noise-5",
                       "defocus_blur-5","fog-5", "zoom_blur-5", "frost-5", "glass_blur-5", "impulse_noise-5", "contrast-5",
                       "jpeg_compression-5", "elastic_transform-5"]
    else:
        corruptions = [cor for cor in args.corruption.split()]

    wandb.login()
    run = wandb.init(
        project="mySoTTA",
        config=args
    )
    run.config["note"] = "SAM norm"

    source_dataset = CIFAR10Dataset(
        file_path=os.path.join(data_config["root_path"], "CIFAR-10-C"),
        domains=["original"],
        transform='src',
    )

    val_dataset = CIFAR10Dataset(
        file_path=os.path.join(data_config["root_path"], "CIFAR-10-C"),
        domains=["test"],
        transform='val',
    )

    ckpt_path = os.path.join(args.checkpoint_dir, args.method, str(args.seed))
    os.makedirs(ckpt_path, exist_ok=True)
    model = SoTTA(source_dataset, val_dataset, checkpoint_path=ckpt_path, **pretrain_config)

    # Load checkpoint
    if not args.use_checkpoint:
        start_epoch = 0
    else:
        start_epoch = model.load_checkpoint() + 1
    print(f"Starting epoch {start_epoch}")

    # Source training
    best_acc, best_epoch = 0, 0
    for epoch in range(start_epoch, model.epochs):
        model.train()
        avg_loss, avg_acc = model.evaluation()

        if avg_acc > best_acc:
            best_acc = avg_acc
            best_epoch = epoch

        wandb.log({"accuracy": avg_acc, "loss": avg_loss})

        model.save_checkpoint(epoch)

    # Loaded fully-trained
    if best_acc == 0:
        _, best_acc = model.evaluation()
        best_epoch = model.epochs

    print(f'best_acc: {best_acc}, best_epoch: {best_epoch}')

    for corruption in corruptions:
        target_dataset = NoisyDataset(
            domains=corruption,
            transform='val',
            **data_config
        )

        save_path = os.path.join(args.save_dir,
                                 args.method,
                                 data_config["noisy_data"],
                                 corruption,
                                 f"{args.model}_{args.seed}")
        os.makedirs(save_path, exist_ok=True)
        print(f"Saving to: {save_path}")

        # Check checkpoint
        ckpt_exist = os.path.isfile(os.path.join(model.checkpoint_path, "pretrained_checkpoint.pth"))
        if not ckpt_exist:
            warnings.warn("WARNING: No pretrained checkpoint in online mode")
        # Reload model
        model = SoTTA(source_dataset, val_dataset, checkpoint_path=ckpt_path,
                     **pretrain_config)  # Mostly dummy, to ensure proper reset only
        if ckpt_exist:
            model.load_checkpoint()

        model.setup_online(target_dataset=target_dataset, save_path=save_path, **online_config)
        for epoch in range(len(target_dataset)):
            if args.noisy_data == "repeat":
                attack_online(model, epoch, args.tta_attack_step)
            else:
                model.train_online(epoch)

            if epoch > model.batch_size and len(model.json["accuracy"]) > 0:
                wandb.log({
                    f"{corruption}_online_accuracy": model.json["accuracy"][-1],
                    f"{corruption}_online_f1_macro": model.json["f1_macro"][-1],
                    # f"{corruption}_memory_occupancy": model.mem.get_occupancy(),
                    # f"{corruption}_online_confidence": np.mean(model.json['confidence']),
                })

            model.dump_eval_online_result()