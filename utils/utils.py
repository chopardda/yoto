from omegaconf import DictConfig, MissingMandatoryValue

def print_dict(d, indent=0):
    """Recursively and safely print an OmegaConf dictionary, handling missing values."""
    for key in d:
        try:
            value = d[key]
        except MissingMandatoryValue:
            print("  " * indent + f"{key}: MISSING")
            continue

        if isinstance(value, DictConfig):
            print("  " * indent + f"{key}:")
            print_dict(value, indent + 4)
        else:
            print("  " * indent + f"{key}: {value}")