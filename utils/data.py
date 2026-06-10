import glob
import torch
import torchvision.transforms.v2.functional as T
import webdataset as wds
from torch.utils.data import IterableDataset, DataLoader
from torch.utils.data import DataLoader
import torch



class UnifiedDataset(IterableDataset):
	def __init__(
		self, src_names, src_dirs, task_src_names, task_names=None,
		task_weights=None, infinite=True, shuffle=True
	):
		super().__init__()
		self.infinite, self.shuffle = infinite, shuffle
		self.srcs = {k: v for k, v in zip(src_names, src_dirs)}
		task_names = task_names or [None] * len(task_src_names)
		task_weights = task_weights or [1.0] * len(task_src_names)
		self.tasks = list(zip(task_src_names, task_names, task_weights))
	
	def _make_generator(self, src_dir):
		h = wds.ignore_and_continue
		ds = wds.WebDataset(
			sorted(glob.glob(f'{src_dir}/*.tar')),
			nodesplitter=wds.split_by_node, workersplitter=wds.split_by_worker,
			handler=h, resampled=self.infinite, shardshuffle=self.shuffle
		).shuffle(10000 if self.shuffle else 0).decode('pil', handler=h)
		for sample in ds:
			yield {
				'json': sample.get('json', None),
				'jpg': sample.get('jpg', None) or sample.get('JPG', None),
				'txt': sample.get('txt', None),
				'cls': int(sample['cls']) if 'cls' in sample else None
			}
	
	def __iter__(self):
		task_src_names = [task[0] for task in self.tasks]
		task_names = [task[1] for task in self.tasks]
		task_weights = [task[2] for task in self.tasks]
		generators = {k: self._make_generator(v) for k, v in self.srcs.items()}
		while generators:
			idx = torch.tensor(task_weights + [0.0]).multinomial(1).item()
			task_src_name, task_name = task_src_names[idx], task_names[idx]
			if task_src_name not in generators:
				continue
			try:
				sample = next(generators[task_src_name])
				sample['task'] = task_name
				sample['source'] = task_src_name
				yield sample
			except StopIteration:
				del generators[task_src_name]
				continue



def build_dataloader(
	dataset, batch_size, num_workers, drop_last=True
):
	def list_of_dict_to_dict_of_list(batch):
		values = zip(*[b.values() for b in batch])
		return {k: list(v) for k, v in zip(batch[0].keys(), values)}
	return DataLoader(
		dataset, batch_size=batch_size, shuffle=False,
		num_workers=num_workers, persistent_workers=True,
		pin_memory=True, prefetch_factor=2, drop_last=drop_last,
		 collate_fn=list_of_dict_to_dict_of_list
	)