#!/bin/bash

#source ~/.bashrc
#conda init bash
source /cluster/home/dchopard/software/anaconda/etc/profile.d/conda.sh
conda activate nds

export WANDB_LOCAL_URL="http://wandb-vogtlab.leomed.ethz.ch:3232"
export WANDB_API_KEY="local-bb9ecfbb556133cc551afc6243a1ba0ebc7fb7ff"

wandb_entity="dchopard"
project_name="gene_selection_covid_pbmc"
dir_experiments="/cluster/work/vogtlab/Group/dchopard/GeneSelection/multi-omics-project/subset_selection/experiments"
dir_data_base="/cluster/work/vogtlab/Group/dchopard/GeneSelection/multi-omics-project/subset_selection/data"
logdir="${dir_experiments}/logs"
inputdata="${dir_data_base}/GSE154567_combined_dataset_v3_15_1000.h5"


device="cuda"  # 'cuda' if you are using a GPU
seeds=(1)
n_epochs=(1000)
learning_rates=(5e-3)
num_steps_annealing=(1000)
config_name="mtl_pbmc"

for n_e in ${n_epochs[@]}; do
for lr in ${learning_rates[@]}; do
for n_steps in ${num_steps_annealing[@]}; do
for seed in ${seeds[@]}; do
# sbatch -c 8 -t 20:00:00 -p gpu --gres=gpu:1 --mem-per-cpu=4096 \
#  --wrap="python main_subset_selection.py"
python main_subset_selection.py \
	--config-name="${config_name}" \
	data.dir_data="${dir_data_base}" \
	data.fn_data="${inputdata}" \
	log.dir_logs="${logdir}" \
	log.dir_results="${logdir}" \
	log.wandb_local_instance="True" \
	log.wandb_entity="${wandb_entity}" \
	model.lr="${lr}" \
	model.n_epochs="${n_e}" \
	model.num_steps_annealing="${n_steps}" \
	seed="${seed}"
done
done
done
done
