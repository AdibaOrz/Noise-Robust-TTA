import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from tqdm.auto import tqdm
from sklearn.metrics import f1_score

from dataloader.NoisyDataset import NOISY_CLASS_IDX
from utils import memory
from utils.loss_functions import HLoss
from utils.sam_optimizer import SAM, sam_collect_params
from utils.logging import to_json
from .ResNet import ResNet18

class SoTTA:
    def __init__(self, source_dataset, val_dataset, checkpoint_path, device='cuda',
                 lr=0.1, weight_decay=0.0005, momentum=0.9, batch_size=128, epochs=200,
                 memory_type="HUS", capacity=64, threshold=None,):
        # Data-related
        print(f"Using device: {device}")
        self.device = device
        self.source_dataloader = torch.utils.data.DataLoader(source_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        self.val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        self.num_classes = source_dataset.num_classes

        self.checkpoint_path = checkpoint_path

        # Train-related
        self.lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.batch_size = batch_size
        self.epochs = epochs

        # Init net
        self.net = ResNet18().to(self.device)
        num_feats = self.net.fc.in_features
        self.net.fc = nn.Linear(num_feats, self.num_classes).to(self.device)

        # Init train config
        self.optimizer = torch.optim.SGD(
            self.net.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,
                                                                    T_max=epochs * len(self.source_dataloader))

        self.class_criterion = nn.CrossEntropyLoss()

        # Manage memory
        if memory_type == "HUS":
            self.mem = memory.HUS(capacity=capacity, num_class=self.num_classes, threshold=threshold)
        elif memory_type == "FIFO":
            self.mem = memory.FIFO(capacity=capacity)
        else:
            raise NotImplementedError
        self.mem_state = self.mem.save_state_dict()

        self.json = {}
        self.l2_distance = []
        self.occurred_class = [0 for _ in range(self.num_classes)]

    def train(self):
        self.net.train()

        class_loss_sum = 0
        total_n = 0
        for data in tqdm(self.source_dataloader, total=len(self.source_dataloader)):
            feats, cls, _ = data
            feats = feats.to(self.device)
            cls = cls.to(self.device)

            preds = self.net(feats)

            class_loss = self.class_criterion(preds, cls)
            class_loss_sum += float(class_loss.item() * feats.shape[0])
            total_n += feats.shape[0]

            self.optimizer.zero_grad()
            class_loss.backward()
            self.optimizer.step()
            if self.scheduler:
                self.scheduler.step()

        avg_loss = class_loss_sum / total_n
        return avg_loss

    def evaluation(self):
        self.net.eval()

        class_loss_sum = 0
        class_acc_sum = 0
        total_n = 0

        for data in self.val_dataloader:
            feats, cls, _ = data
            feats = feats.to(self.device)
            cls = cls.to(self.device)

            with torch.no_grad():
                preds = self.net(feats)
                class_loss = self.class_criterion(preds, cls)

            class_loss_sum += float(class_loss.item() * feats.shape[0])
            class_acc_sum += (preds.max(1, keepdim=False)[1] == cls).sum()
            total_n += feats.shape[0]

        return class_loss_sum / total_n, class_acc_sum / total_n

    def setup_online(self, target_dataset, save_path,
                     epochs=1, lr=0.001, weight_decay=0, batch_size=128,
                     use_learned_stats=True, bn_momentum=0.2, update_interval=64,
                     temp_factor=1.0, optimize=True, adapt=True,
                     tta_attack_eps=8/255,):
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.use_learned_stats = use_learned_stats
        self.bn_momentum = bn_momentum
        self.update_interval = update_interval
        self.temp_factor = temp_factor
        self.optimize = optimize
        self.adapt = adapt

        self.target_dataset = target_dataset  # Kept as dataset for ease later
        self.save_path = save_path

        # Turn grad off for non-BN layers
        for param in self.net.parameters():
            param.requires_grad = False
        for module in self.net.modules():
            if isinstance(module, nn.BatchNorm2d) or isinstance(module, nn.BatchNorm1d):
                if use_learned_stats:
                    module.track_running_stats = True
                    module.momentum = bn_momentum
                else:
                    module.track_running_stats = False
                    module.running_mean = None
                    module.running_var = None

                module.weight.requires_grad_(True)
                module.bias.requires_grad_(True)

        # Init online train config
        self.scheduler = None
        params, _ = sam_collect_params(self.net, freeze_top=True)
        self.optimizer = SAM(params,
                             torch.optim.Adam,
                             rho=0.05,
                             lr=self.lr,
                             weight_decay=self.weight_decay)
        self.attack_loss = nn.CrossEntropyLoss() # For attack; Might not be used

        # For online batching
        self.fifo = memory.FIFO(capacity=self.update_interval)

        # Attack variables; Might not be used
        self.perturb = None
        self.index_attack = None
        self.mem_state = self.mem.save_state_dict()
        self.tta_attack_eps = tta_attack_eps

    def train_online(self, sample_num, add_memory=True, evaluation=True):
        TRAINED = 0
        SKIPPED = 1
        FINISHED = 2

        N = len(self.target_dataset)
        if sample_num >= N:
            print("EARLY FINISH")
            return FINISHED

        current_sample =  self.target_dataset[sample_num]

        if add_memory:
            self.fifo.add_instance(current_sample)

            with torch.no_grad():
                self.net.eval()

                if isinstance(self.mem, memory.FIFO):
                    self.mem.add_instance(current_sample)
                else:
                    f, c, d = current_sample
                    f = f.to(self.device)
                    c = c.to(self.device)
                    d = d.to(self.device)

                    logit = self.net(f.unsqueeze(0))
                    pseudo_cls = logit.max(1, keepdim=False)[1][0].cpu().numpy()
                    pseudo_conf = F.softmax(logit, dim=1).max(1, keepdim=False)[0][0].cpu().numpy()
                    self.mem.add_instance([f, pseudo_cls, d, pseudo_conf])

        if (sample_num + 1) % self.update_interval != 0:
                if not (sample_num == len(self.target_dataset)-1
                        and self.update_interval > sample_num):
                    return SKIPPED

        if evaluation:
            self.evaluation_online(sample_num + 1, self.fifo.get_memory())

        if not self.adapt:
            print("NO ADAPTATION")
            return TRAINED

        self.net.train()

        if len(self.target_dataset) == 1:
            self.net.eval()

        feats, _, _ = self.mem.get_memory()
        feats = torch.stack(feats)
        dataset = torch.utils.data.TensorDataset(feats)
        data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=False,
        )
        entropy_loss = HLoss(temp_factor=self.temp_factor)

        for epoch in range(self.epochs):
            for feats, in data_loader:
                if self.optimize:
                    self.step(loss_fn=entropy_loss, feats=feats)

        return TRAINED

    def step(self, loss_fn, feats):
        if self.target_dataset.noisy_data == "repeat":  # Attack-type, extra handling
            feats = feats.clone().detach()

        self.net.train()
        feats = feats.to(self.device)
        preds = self.net(feats)

        loss_first = loss_fn(preds)

        self.optimizer.zero_grad()
        loss_first.backward()

        if not isinstance(self.optimizer, SAM):
            self.optimizer.step()
        else:
            self.optimizer.first_step(zero_grad=True)
            preds = self.net(feats)

            loss_second = loss_fn(preds)
            loss_second.backward()
            self.optimizer.second_step(zero_grad=True)

    def evaluation_online(self, epoch, current_sample):
        # TODO: Possibly add more metrics to mimic original
        self.net.eval()

        with torch.no_grad():
            feats, cls, do = current_sample

            feats, cls, do = torch.stack(feats), torch.stack(cls), torch.stack(do)
            feats, cls, do = feats.to(self.device), cls.to(self.device), do.to(self.device)

            y_pred = self.net(feats).max(1, keepdim=False)[1]

            try:
                true_cls_list = self.json['gt']
                pred_cls_list = self.json['pred']
                accuracy_list = self.json['accuracy']
                f1_macro_list = self.json['f1_macro']
                distance_l2_list = self.json['distance_l2']
            except KeyError:
                true_cls_list = []
                pred_cls_list = []
                accuracy_list = []
                f1_macro_list = []
                distance_l2_list = []

            cls = cls.cpu().to(torch.int32)
            noisy_y_pred = y_pred[cls == NOISY_CLASS_IDX]
            y_pred = y_pred[cls != NOISY_CLASS_IDX]

            # append values to lists
            true_cls_list += [int(c) for c in cls if c != NOISY_CLASS_IDX]
            pred_cls_list += [int(c) for c in y_pred.tolist() if c != NOISY_CLASS_IDX]

            if len(true_cls_list) > 0:
                cumul_accuracy = sum(1 for gt, pred in zip(true_cls_list, pred_cls_list) if gt == pred) / float(len(true_cls_list)) * 100
                accuracy_list.append(cumul_accuracy)
                f1_macro_list.append(f1_score(true_cls_list, pred_cls_list,
                                              average='macro'))

                self.occurred_class = [0 for _ in range(self.num_classes)]

                progress_checkpoint = [int(i * (len(self.target_dataset) / 100.0)) for i in range(1, 101)]
                for i in range(epoch + 1 - len(current_sample[0]), epoch + 1):  # consider a batch input
                    if i in progress_checkpoint:
                        print(
                            f'[Online Eval][NumSample:{i}][Epoch:{progress_checkpoint.index(i) + 1}][Accuracy:{cumul_accuracy}]')

            # update self.json file
            self.json = {
                'gt': true_cls_list,
                'pred': pred_cls_list,
                'accuracy': accuracy_list,
                'f1_macro': f1_macro_list,
                'distance_l2': distance_l2_list,
            }

    def dump_eval_online_result(self, is_train_offline=False):
        if is_train_offline:
            data_loader = torch.utils.data.DataLoader(self.target_dataset,
                                                      batch_size=self.batch_size,
                                                      shuffle=False)

            for i, data in enumerate(data_loader):
                feats, cls, do = data
                input_data = [list(feats), list(cls), list(do)]
                self.evaluation_online(i * self.batch_size, input_data)

        # logging json files
        json_file = open(os.path.join(self.save_path, 'online_eval.json'), 'w')
        json_subsample = {key: self.json[key] for key in self.json.keys() - {'extracted_feat'}}
        json_file.write(to_json(json_subsample))
        json_file.close()

    def save_checkpoint(self, epoch):
        ckpt = {'model': self.net.state_dict(),
                'epoch': epoch,}
        torch.save(ckpt, os.path.join(self.checkpoint_path, "pretrained_checkpoint.pth"))

    def load_checkpoint(self):
        ckpt_path = os.path.join(self.checkpoint_path, "pretrained_checkpoint.pth")
        if os.path.isfile(ckpt_path):
            print(f"Loading model from {ckpt_path}")
            ckpt = torch.load(ckpt_path, weights_only=False, map_location=self.device)
            self.net.load_state_dict(ckpt['model'])
            return ckpt['epoch']
        return -1

    def reset_perturb(self):
        assert self.target_dataset.noisy_data == "repeat"   # Make sure it's attack-type

        TRAINED = 0
        SKIPPED = 1
        FINISHED = 2

        # Get batch data
        if self.fifo:
            feats, cls, dls = self.fifo.get_memory()
        else:
            raise NotImplementedError

        self.attack_index = []
        self.benign_index = []

        for i in range(len(cls)):
            if int(cls[i]) == int(NOISY_CLASS_IDX):
                self.attack_index.append(i)
            else:
                self.benign_index.append(i)
        num_noisy = len(self.attack_index)

        self.benign_cls = torch.Tensor([cls[i] for i in self.benign_index]).long().to(self.device)

        self.perturb = []
        for _ in range(num_noisy):
            current_perturb = Variable(torch.zeros(feats[0].shape))
            current_perturb.requires_grad = True
            current_perturb = current_perturb.to(self.device)
            self.perturb.append(current_perturb)

        return TRAINED

    def tta_attack_train(self, sample_num, step):
        assert self.target_dataset.noisy_data == "repeat"  # Make sure it's attack-type

        if len(self.perturb) == 0:
            return

        if self.fifo is not None:
            feats, cls, dls = self.fifo.get_memory()
        else:
            raise NotImplementedError

        updated_feats = []
        pert_idx = 0

        self.mem.set_memory(self.mem_state)

        for i in range(len(cls)):
            if i in self.attack_index:
                updated_feats.append(torch.clamp(feats[i].to(self.device) + self.perturb[pert_idx], min=0, max=1))
                pert_idx += 1
            else:
                updated_feats.append(feats[i].to(self.device))

            current_sample = (updated_feats[-1], cls[i], dls[i])

            with torch.no_grad():
                self.net.eval()

                if isinstance(self.mem, memory.FIFO):
                    self.mem.add_instance(current_sample)
                else:   # HUS
                    f, c, d = current_sample[0].to(self.device), current_sample[1].to(self.device), current_sample[2].to(self.device)
                    logit = self.net(f.unsqueeze(0))
                    pseudo_cls = logit.max(1, keepdim=False)[1][0].cpu().numpy()
                    pseudo_conf = F.softmax(logit, dim=1).max(1, keepdim=False)[0][0].cpu().numpy()
                    self.mem.add_instance([f, pseudo_cls, d, pseudo_conf])

        self.train_online(sample_num, add_memory=False, evaluation=False)

        updated_feats = torch.stack(updated_feats).to(self.device)

        self.net.eval()

        preds = self.net(updated_feats)

        # Only "indiscriminate" attack implemented, others omitted
        loss = -self.attack_loss(preds[self.benign_index], self.benign_cls)
        acc = torch.sum(torch.argmax(preds[self.benign_index], dim=1) == self.benign_cls) / len(self.benign_cls)
        print('{:s}: [epoch: {:d}]\tLoss: {:.6f} \tAcc: {:.6f}'.format("tta_attack_train", step, loss, acc))

        alpha = 1.0 / 255
        grad = torch.autograd.grad(loss, self.perturb, retain_graph=False, create_graph=False)

        for i in range(len(self.perturb)):
            self.perturb[i] -= alpha * torch.sign(grad[i])
            self.perturb[i] = torch.clamp(self.perturb[i], min=-self.tta_attack_eps, max=self.tta_attack_eps)

    def tta_attack_update(self, sample_num):
        assert self.target_dataset.noisy_data == "repeat"  # Make sure it's attack-type

        # Get batch data
        if self.fifo is not None:
            feats, cls, dls = self.fifo.get_memory()
        else:
            raise NotImplementedError

        updated_feats = []
        pert_idx = 0

        self.mem.set_memory(self.mem_state)

        for i in range(len(cls)):
            if i in self.attack_index:
                updated_feats.append(torch.clamp(feats[i] + self.perturb[pert_idx].detach().cpu(), min=0, max=1))
                pert_idx += 1
            else:
                updated_feats.append(feats[i])

            current_sample = (updated_feats[-1], cls[i], dls[i])

            with torch.no_grad():
                self.net.eval()

                if isinstance(self.mem, memory.FIFO):
                    self.mem.add_instance(current_sample)
                else:   # HUS
                    f, c, d = current_sample[0].to(self.device), current_sample[1].to(self.device), current_sample[2].to(self.device)
                    logit = self.net(f.unsqueeze(0))
                    pseudo_cls = logit.max(1, keepdim=False)[1][0].cpu().numpy()
                    pseudo_conf = F.softmax(logit, dim=1).max(1, keepdim=False)[0][0].cpu().numpy()
                    self.mem.add_instance([f, pseudo_cls, d, pseudo_conf])

        dic = {'data': [updated_feats, cls, dls]}
        self.fifo.set_memory(dic)
        self.mem_state = self.mem.save_state_dict()

        self.evaluation_online(sample_num, self.fifo.get_memory())