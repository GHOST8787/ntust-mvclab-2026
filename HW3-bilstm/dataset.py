from typing import List, Dict

import torch
import numpy as np
from torch.utils.data import Dataset

from utils import Vocab


class SeqClsDataset(Dataset):
    def __init__(
        self,
        data: List[Dict],
        vocab: Vocab,
        label_mapping: Dict[str, int],
        max_len: int,
    ):
        self.data = data
        self.vocab = vocab
        self.label_mapping = label_mapping
        self._idx2label = {idx: intent for intent, idx in self.label_mapping.items()}
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index) -> Dict:
        instance = self.data[index]
        return instance

    @property
    def num_classes(self) -> int:
        return len(self.label_mapping)

    def collate_fn(self, samples: List[Dict]) -> Dict:
        """把一個 batch 的變長句子 pad 成一樣長、token 轉 id。

        輸入每個 sample 長這樣：
            {'text': 'how do i play music', 'intent': 'play_music', 'id': 'train-0'}

        回傳：
            {
                'features': list[list[int]] — padded token ids，長度 == self.max_len
                'labels':   list[int]       — 每個 sample 的 intent id；如果沒有 'intent' 就回空 list
                'ids':      list[str]       — 原本的 sample id
            }
        """
        # 1. 先把每個 sample 的 text 用空白切成 token list
        #    例如 'how do i play music' -> ['how', 'do', 'i', 'play', 'music']
        batch_tokens = [sample["text"].split() for sample in samples]

        # 2. 用 vocab 把 tokens 轉成 id，並 pad 到固定長度 self.max_len
        #    encode_batch 會自動處理 padding（用 pad_id=0 補到 max_len）
        features = self.vocab.encode_batch(batch_tokens, to_len=self.max_len)

        # 3. 收集 ids（一定有）
        ids = [sample["id"] for sample in samples]

        # 4. 收集 labels（test 集可能沒有 'intent' 欄位，所以要判斷）
        #    只要其中一個 sample 沒有 'intent'，就回傳空 list
        if "intent" in samples[0]:
            labels = [self.label2idx(sample["intent"]) for sample in samples]
        else:
            labels = []

        # 5. 打包回傳
        return {
            "features": features,
            "labels": labels,
            "ids": ids,
        }

    def label2idx(self, label: str):
        return self.label_mapping[label]

    def idx2label(self, idx: int):
        return self._idx2label[idx]


class SlotTagDataset(Dataset):
    def __init__(
        self,
        data: List[Dict],
        vocab: Vocab,
        label_mapping: Dict[str, int],
        max_len: int,
    ):
        self.data = data
        self.vocab = vocab
        self.label_mapping = label_mapping
        self._idx2label = {idx: intent for intent, idx in self.label_mapping.items()}
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index) -> Dict:
        instance = self.data[index]
        return instance

    @property
    def num_classes(self) -> int:
        return len(self.label_mapping)

    @staticmethod
    def padd_label() -> int:
        return "O"

    def collate_fn(self, samples: List[Dict]) -> Dict:
        """把一個 batch 的變長 BIO 標註序列 pad 成一樣長。

        輸入每個 sample 長這樣：
            {'tokens': ['i', 'want', 'it', 'at', '7pm'],
             'tags':   ['O', 'O', 'O', 'O', 'B-time'],
             'id': 'train-0'}

        回傳：
            {
                'tokens': list[list[int]] — padded token ids，長度 == self.max_len
                'length': list[int]       — 原本沒 pad 的長度（eval 用 seqeval 時要用）
                'ids':    list[str]       — 原本的 id
                'tags':   list[list[int]] — padded tag ids；test 時可能沒有 'tags' 就回空 list
                                            PAD 位置的 tag id = self.num_classes（當作額外一類）
            }
        """
        # 1. slot 任務的 tokens 已經是 list，不用再 split
        batch_tokens = [sample["tokens"] for sample in samples]

        # 2. 記錄每個 sample 原本的長度（給 eval 階段 seqeval 用，要知道要裁到哪裡）
        #    max_len 是最大長度，真實長度不能超過它
        lengths = [min(len(tokens), self.max_len) for tokens in batch_tokens]

        # 3. 用 vocab encode + pad
        token_ids = self.vocab.encode_batch(batch_tokens, to_len=self.max_len)

        # 4. ids
        ids = [sample["id"] for sample in samples]

        # 5. 處理 tags（test 可能沒有）
        if "tags" in samples[0]:
            tags = []
            for sample_idx, sample in enumerate(samples):
                # 把每個 tag 轉 id
                tag_ids = [self.label2idx(t) for t in sample["tags"]]
                # 裁切 + padding 到 max_len
                # 裁切超長的部分
                tag_ids = tag_ids[:self.max_len]
                # pad 到 max_len：PAD 位置用 self.num_classes 當作「額外一類」
                # （因為 model 輸出 num_class+1 個 logits，其中最後一個是 PAD）
                pad_length = self.max_len - len(tag_ids)
                tag_ids = tag_ids + [self.num_classes] * pad_length
                tags.append(tag_ids)
        else:
            tags = []

        # 6. 打包回傳
        return {
            "tokens": token_ids,
            "length": lengths,
            "ids": ids,
            "tags": tags,
        }

    def label2idx(self, label: str):
        return self.label_mapping[label]

    def idx2label(self, idx: int):
        if idx == self.num_classes:
            return self.padd_label()
        return self._idx2label[idx]
