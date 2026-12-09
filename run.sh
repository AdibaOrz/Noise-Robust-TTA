# Array of seeds
seeds=(0 1 2 3 4)
# Available GPU idxs
gpus=(0 1 2 3 4)
#export CUDA_VISIBLE_DEVICES=0,1,2,3,5
# Your conda environment name
ENV_NAME="SimpleTTA"

for seed in "${seeds[@]}"; do
  # Original
  tmux new-session -d -s "original$seed"
  tmux send-keys -t "original$seed" "conda activate $ENV_NAME" C-m
  tmux send-keys -t "original$seed" "python main.py --seed $seed --device cuda:${gpus[seed]} --use_checkpoint --adapt --optimize --tgt_use_learned_stats" C-m

  # Near
  tmux new-session -d -s "near$seed"
  tmux send-keys -t "near$seed" "conda activate $ENV_NAME" C-m
  tmux send-keys -t "near$seed" "python main.py --seed $seed --device cuda:${gpus[seed]} --use_checkpoint --adapt --optimize --tgt_use_learned_stats --noisy_data cifar100 --noisy_size 10000" C-m

  # Far
  tmux new-session -d -s "far$seed"
  tmux send-keys -t "far$seed" "conda activate $ENV_NAME" C-m
  tmux send-keys -t "far$seed" "python main.py --seed $seed --device cuda:${gpus[seed]} --use_checkpoint --adapt --optimize --tgt_use_learned_stats --noisy_data mnist" C-m

  # Attack
  tmux new-session -d -s "attack$seed"
  tmux send-keys -t "attack$seed" "conda activate $ENV_NAME" C-m
  tmux send-keys -t "attack$seed" "python main.py --seed $seed --device cuda:${gpus[seed]} --use_checkpoint --adapt --optimize --tgt_use_learned_stats --noisy_data repeat --tta_attack_step 10 --tta_attack_eps 0.1" C-m

  # Noise
  tmux new-session -d -s "noise$seed"
  tmux send-keys -t "noise$seed" "conda activate $ENV_NAME" C-m
  tmux send-keys -t "noise$seed" "python main.py --seed $seed --device cuda:${gpus[seed]} --use_checkpoint --adapt --optimize --tgt_use_learned_stats --noisy_data uniform --noisy_size 10000" C-m
done