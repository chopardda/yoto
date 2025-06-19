## Add a new dataset

in `NDSConfig.py`:

- add a dataclass with the template

```python
@dataclass()
class NEWDataConfig(DataConfig):
	name: str = "new_dataset_name"
	
	dir_data: str = "<PATH/TO/DATADIR>"
	fn_data: str = "<PATH/TO/FILE.h5mu>"
	
	num_features_transcripts: int = <number_of_transcripts_in_dataset>
	num_features_proteins: int = <number_of_proteins_in_dataset>
```

in `main_subset_selection.py`: 

- import new dataclass `from config.NDSConfig import NEWDataConfig`
- add `cs.store(group="data", name="new_dataset_name", node=NEWDataConfig)`

## To use new dataset

in `config.yaml`:

- set in `defaults`
    - `data: new_dataset_name`



# Changed Files for the Dataloading Pipeline

- All files in `config/`
    - `mtl.yaml` was renamed to `mtl_MMA.yaml` for clarity
	- Please check `NDSConfig.py` because the default parameters differed in the branches
	- Instead of hardcoding the paths in the config files, I added the `dir_data` and `fn_data` parameters, as well as the wandb parameters to the config files `mtl_xxx.yaml` 
	- Added parameters for data transformation -> `X_transform`, `scale_data`, `targets_log_transform`
	- Added parameters for the selected rna and protein layers -> `rna_layer`, `protein_layer` (For the MMA and HCY datasets)
	
- `utils/dataset.py`
	- `dataset_VISp.py`was merged into `dataset.py` 

# Datasets

- Current datasets can be found on the [polybox](https://polybox.ethz.ch/index.php/apps/files/files/3583729627?dir=/Shared/NDS_multiomics). For VISp and COVID, only used the preprocessed files. 
	- MMA: `integrated_filtered_wo_genomics_only_samples.h5mu`
	- VISp: `mtl_visp_data.h5ad` (already preprocessed)
	- COVID: `mtl_covid_data.h5ad` (already preprocessed)
	- hcy: `hcyomics_integrated_filtered_core.h5mu`

- Not used datasets on polybox:
	- VISp: `GSE154567_RAW` folder [(not processed)](https://polybox.ethz.ch/index.php/s/riYqVec4oSvAm45)
	- COVID: ...

- Additional info:
	- MMA: [corresponding paper](https://www.nature.com/articles/s42255-022-00720-8)
	- VISp: [original dataset source](https://eth.slack.com/archives/C067SEW7GG3/p1743007133818519) and [corresponding paper](https://www.nature.com/articles/s41467-023-37392-1)
	- Covid-PBMC: [original dataset source](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE154567) and [corresponding paper](https://icml-compbio.github.io/icml-website-2022/2022/papers/WCBICML2022_paper_18.pdf)

Check the `dataloading.ipynb` notebook if you want to see how the dataloading pipeline works. 


