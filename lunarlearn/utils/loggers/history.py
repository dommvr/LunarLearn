import json
import csv


class History:
    """
    Training history tracker for logging and visualizing metrics over time.

    Stores metrics (loss, accuracy, learning rate, etc.) for each epoch or step.
    Supports export to JSON/CSV and convenient plotting of logged values.

    Attributes:
        records (list[dict]): A list of dictionaries, each containing metric
            names and their recorded values for a given epoch.

    Example:
        >>> history = History()
        >>> history.add(train_loss=0.45, val_loss=0.50, lr=0.001)
        >>> history.add(train_loss=0.30, val_loss=0.35, lr=0.0005)
        >>> history.plot(('train_loss', 'val_loss'))

        >>> history.to_json("training_log.json")
        >>> history.to_csv("training_log.csv")
    """
    def __init__(self):
        """Initialize an empty training history"""
        self.records = []

    def get_config(self):
        """Return a configuration dictionary containing the recorded metrics."""
        from lunarlearn.utils.serialization import serialize_value

        init_params = []
        extra_params = ["records"]

        return {
            "module": self.__class__.__module__,
            "class": self.__class__.__name__,
            "params": {
                k: serialize_value(v)
                for k, v in self.__dict__.items()
                if k in init_params
            },
            "extra": {
                k: serialize_value(v)
                for k, v in self.__dict__.items()
                if k in extra_params
            }
        }

    @classmethod
    def from_config(cls, config):
        """Rebuild a history from a trusted configuration dictionary."""
        import importlib

        # Import the module and class
        module = importlib.import_module(config["module"])
        klass = getattr(module, config["class"])

        # Initialize object with params
        obj = klass(**config.get("params", {}))

        # Set extra attributes after init
        for k, v in config.get("extra", {}).items():
            setattr(obj, k, v)

        return obj

    def add(self, **metrics):
        """
        Add a new epoch entry.
        Example: history.add(loss=..., acc=..., lr=...)
        """
        self.records.append(metrics)

    def to_dict(self):
        """
        Returns a dictionary: keys are names, values are lists per epoch
        """
        output = {}
        for item in self.records:
            for k, v in item.items():
                output.setdefault(k, []).append(v)
        return output

    def to_json(self, path):
        """
        Save records to a JSON file, converting backend arrays and scalars.
        """
        serializable_records = []
        for record in self.records:
            new_record = {}
            for k, v in record.items():
                if hasattr(v, "tolist"):
                    new_record[k] = v.tolist()
                else:
                    new_record[k] = v
            serializable_records.append(new_record)

        with open(path, "w") as f:
            json.dump(serializable_records, f, indent=2)

    def to_csv(self, path):
        """
        Write all metrics in first-seen order, leaving missing fields empty.
        """
        keys = list(dict.fromkeys(key for row in self.records for key in row))
        serializable_records = []
        for rec in self.records:
            new_rec = {}
            for k, v in rec.items():
                if hasattr(v, 'tolist'):  # works for np/cp arrays
                    new_rec[k] = v.tolist()
                else:
                    new_rec[k] = v
            serializable_records.append(new_rec)

        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(serializable_records)

    @classmethod
    def _from_records(cls, records):
        config = cls().get_config()
        config["extra"]["records"] = records
        return cls.from_config(config)

    @classmethod
    def from_json(cls, path):
        """Read a JSON file exported by to_json and return a new History.

        Numeric metrics become floats and nulls become None. Invalid JSON
        raises ValueError. The path may be a string or path-like object.
        """
        with open(path) as stream:
            return cls._from_records(json.load(stream, parse_int=float))

    @classmethod
    def from_csv(cls, path):
        """Return a History from a CSV file at a string or path-like path.

        Empty fields become None. Nonempty fields must be numeric and
        are parsed as floats, raising ValueError for invalid input.
        """
        with open(path, newline="") as stream:
            return cls._from_records([
                {k: float(v) if v else None for k, v in row.items()}
                for row in csv.DictReader(stream)
            ])

    def plot(self, keys=('loss','val_loss','acc','val_acc'), save=None):
        """
        Plot one or more metrics stored in history.
        Missing values leave gaps and empty series are skipped.

        Args:
            keys (iterable): Metric names, defaulting to training and validation loss and accuracy.
            save (str or path-like, optional): Save the plot here instead of displaying it.

        Raises:
            ImportError: Matplotlib is unavailable.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "History.plot() requires matplotlib. Install it with: pip install matplotlib"
            ) from exc

        plt.figure(figsize=(10,4))
        for key in keys:
            # Keep gaps aligned with their epochs, including absent CSV fields.
            values = [row.get(key) for row in self.records]
            if any(value is not None for value in values):
                plt.plot([None if x is None else float(x) for x in values], label=key)

        plt.xlabel("Epoch")
        plt.legend()
        plt.grid(True)

        if save is not None:
            plt.savefig(save, dpi=200, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
