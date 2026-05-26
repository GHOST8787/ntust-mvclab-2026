"""Held-out evaluation for the slot tagger.

用法:
    python test_slot.py --test_file data/slot/eval.json --ckpt_path ckpt/slot/best.ckpt

會印出:
    - seqeval classification_report (strict, IOB2)
    - Joint Accuracy
    - Token Accuracy
    - F1
"""

import json
import pickle
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from seqeval.metrics import classification_report, f1_score
from seqeval.scheme import IOB2

from dataset import SlotTagDataset
from model import SlottTagger
from utils import Vocab


def main(args):
    # 載入 vocab
    with open(args.cache_dir / "vocab.pkl", "rb") as f:
        vocab: Vocab = pickle.load(f)

    # 載入 tag 對應表
    tag_idx_path = args.cache_dir / "tag2idx.json"
    tag2idx: Dict[str, int] = json.loads(tag_idx_path.read_text())

    # 讀資料並確認是 labeled
    data = json.loads(args.test_file.read_text())
    assert len(data) > 0, "Test file is empty."
    assert "tags" in data[0], (
        "Test file must be labeled (each sample needs a 'tags' field). "
        "Unlabeled JSON files are not supported."
    )

    dataset = SlotTagDataset(data, vocab, tag2idx, args.max_len)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=dataset.collate_fn,
        shuffle=False,
    )

    embeddings = torch.load(args.cache_dir / "embeddings.pt")

    model = SlottTagger(
        embeddings,
        args.hidden_size,
        args.num_layers,
        args.dropout,
        args.bidirectional,
        dataset.num_classes,
    ).to(args.device)

    ckpt = torch.load(args.ckpt_path, map_location=args.device)
    model.load_state_dict(ckpt)
    model.eval()

    # === TODO: inference loop，收集字串 tag 給 seqeval ===
    y_true = []           # list[list[str]] — 每個 sample 一個 tag 字串 list
    y_pred = []           # 同上
    joint_correct = 0     # 整句全對的樣本數
    total = 0             # 總樣本數
    token_correct = 0     # token-level 對的數量
    token_total = 0       # token 總數

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Test"):
            # 1. 拿 tokens / tags / length，送 device
            tokens = torch.tensor(batch["tokens"]).to(args.device)
            tags = torch.tensor(batch["tags"]).to(args.device)
            lengths = batch["length"]  # list[int]

            # 2. Forward
            logits = model(tokens)  # (batch, num_class, seq_len)

            # 3. argmax 取每個 token 的預測 tag id
            preds = logits.argmax(dim=1)  # (batch, seq_len)

            # 4. 逐 sample 處理：裁掉 padding、轉字串、累加 metric
            preds_cpu = preds.cpu().numpy()
            tags_cpu = tags.cpu().numpy()
            for i, length in enumerate(lengths):
                # 只看前 length 個 token（後面都是 padding，不算）
                true_seq = [dataset.idx2label(int(tags_cpu[i][j]))
                            for j in range(length)]
                pred_seq = [dataset.idx2label(int(preds_cpu[i][j]))
                            for j in range(length)]
                y_true.append(true_seq)
                y_pred.append(pred_seq)

                # Joint accuracy: 整句每個字都要對
                if true_seq == pred_seq:
                    joint_correct += 1
                total += 1

                # Token-level accuracy
                for t, p in zip(true_seq, pred_seq):
                    token_total += 1
                    if t == p:
                        token_correct += 1

    # 印結果
    print("=" * 60)
    print(classification_report(y_true, y_pred, mode='strict', scheme=IOB2))
    print("Joint Accuracy: {:.4f}  ({} / {})".format(
        joint_correct / total if total else 0.0, joint_correct, total))
    print("Token Accuracy: {:.4f}  ({} / {})".format(
        token_correct / token_total if token_total else 0.0, token_correct, token_total))
    print("F1 (seqeval, strict, IOB2): {:.4f}".format(
        f1_score(y_true, y_pred, mode='strict', scheme=IOB2)))


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "--test_file",
        type=Path,
        help="Path to a labeled test JSON file (must contain 'tags' in each sample).",
        required=True,
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        help="Directory to the preprocessed caches.",
        default="./cache/slot/",
    )
    parser.add_argument(
        "--ckpt_path",
        type=Path,
        help="Path to model checkpoint.",
        required=True,
    )

    # data
    parser.add_argument("--max_len", type=int, default=32)

    # model
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--bidirectional", type=bool, default=True)

    # data loader
    parser.add_argument("--batch_size", type=int, default=512)

    parser.add_argument(
        "--device", type=torch.device, help="cpu, cuda, cuda:0, cuda:1", default="cpu"
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
