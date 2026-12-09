## MedAI Project Year 3
### 높은 수준의 노이즈가 포함된 데이터 스트림에 강건한 테스트 단계 도메인 적응 기술

You can get the required environment using conda and the provided environment.yml file

`conda env create -f environment.yml -n medai3`

### Datasets
The base dataset for this replication is CIFAR10(-C). Source training of the model is on CIFAR10 *only*, and corresponding noises and corruptions will be based on CIFAR10 settings\
For CIFAR10(-C), these extra datasets are used:
* Near: CIFAR100
* Far: MNIST

To download and process CIFAR-10 and CIFAR-100, run the following script:\
`bash download_cifar10c.sh`\
`bash download_cifar100c.sh`

To download MNIST, download from the following link:\
https://zenodo.org/record/3239543 \
and place the extracted dataset in the `./dataset` folder

### Run
To run experiments, use the following recipes for each noise type:
* Benign: \
`python main.py --adapt --optimize --tgt_use_learned_stats`
* Near: \
`python main.py --adapt --optimize --tgt_use_learned_stats --noisy_data cifar100 --noisy_size 10000`
* Far: \
`python main.py --adapt --optimize --tgt_use_learned_stats --noisy_data mnist`
* Attack: \
`python main.py --adapt --optimize --tgt_use_learned_stats --noisy_data repeat --tta_attack_step 10 --tta_attack_eps 0.1`
* Noise: \
`python main.py --adapt --optimize --tgt_use_learned_stats --noisy_data uniform --noisy_size 10000`

After running at least one of the above experiments, you can use the same source-trained base model for other experiments by setting the `--use_checkpoint` flag

Additionally, you can set the seed (default: `0`) using `--seed` and the device (default: `cuda`) using `--device`

### Logs
Logs are automatically uploaded to Wandb if wandb api key is set in environment.

Alternatively, results are stored in `./logs`