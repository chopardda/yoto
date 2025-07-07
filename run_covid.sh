#!/bin/bash

source ~/.bashrc
conda activate nds

wandb_entity="suttetho"
project_name="nds"
dir_experiments="/cluster/work/vogtlab/Group/suttetho/nds/experiments"
logdir="${dir_experiments}/logs"


device="cuda"  # 'cuda' if you are useing a GPU
seeds=(1)
n_epochs=(250)
n_epochs_warmup=(0 10)
n_epochs_k_annealing=(0 50)
learning_rates=(1e-3 5e-4)
n_mc_samples=(1)
config_name="mtl_COVID_ts_biomed"
init_temps=(1.0 10.0)
final_temps=(0.01 0.5)
use_gene_embeddings=(False)
use_only_sel_genes=(False)
use_hard_samples=(True False)
add_gumbel_noise=(True False)
optimizers=("adam" "adamw")
hidden_layers=(2 3 4)


for n_e in ${n_epochs[@]}; do
for n_e_w in ${n_epochs_warmup[@]}; do
for n_e_ka in ${n_epochs_k_annealing[@]}; do
for lr in ${learning_rates[@]}; do
for opt in ${optimizers[@]}; do
for n_mc in ${n_mc_samples[@]}; do
for i_t in ${init_temps[@]}; do
for f_t in ${final_temps[@]}; do
for g_e in ${use_gene_embeddings[@]}; do
for s_g in ${use_only_sel_genes[@]}; do
for nhl in ${hidden_layers[@]}; do
for seed in ${seeds[@]}; do
	sbatch -c 8 -t 08:00:00 -p gpu --gres=gpu:1 --mem-per-cpu=4096 \
	 --wrap="python main_subset_selection.py \
		--config-name=${config_name} \
		log.dir_logs=${logdir} \
		log.dir_results=${logdir} \
		log.wandb_local_instance=True \
		log.wandb_entity=${wandb_entity} \
		model.optimizer=${opt} \
		model.lr=${lr} \
		model.n_epochs=${n_e} \
		model.n_epochs_warmup=${n_e_w} \
		model.n_epochs_k_annealing=${n_e_ka} \
		model.num_hidden_layers=${nhl} \
		model.n_mc=${n_mc} \
		model.init_temp=${i_t} \
		model.final_temp=${f_t} \
		model.use_gene_embeddings=${g_e} \
		model.use_only_sel_genes=${s_g} \
		seed=${seed}"
done
done
done
done
done
done
done
done
done
done
done
done
