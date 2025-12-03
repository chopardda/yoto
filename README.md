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



# Datasets

	- VISp: [original dataset source](https://eth.slack.com/archives/C067SEW7GG3/p1743007133818519) and [corresponding paper](https://www.nature.com/articles/s41467-023-37392-1)
	- Covid-PBMC: [original dataset source](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE154567) and [corresponding paper](https://icml-compbio.github.io/icml-website-2022/2022/papers/WCBICML2022_paper_18.pdf)



