"""Held-out evaluation for the intent classifier.

用法:
    python test_intent.py --test_file data/intent/eval.json --ckpt_path ckpt/intent/best.ckpt

會印出 Test Accuracy。
"""

import json
import pickle
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SeqClsDataset
from model import SeqClassifier
from utils import Vocab


def main(args):
    # 載入前處理過的 vocab
    with open(args.cache_dir / "vocab.pkl", "rb") as f:
        vocab: Vocab = pickle.load(f)

    # 載入 intent label 對應表
    intent_idx_path = args.cache_dir / "intent2idx.json"
    intent2idx: Dict[str, int] = json.loads(intent_idx_path.read_text())

    # 讀入 test 資料並確認它是 labeled（test_intent.py 不支援 unlabeled）
    data = json.loads(args.test_file.read_text())
    assert len(data) > 0, "Test file is empty."
    assert "intent" in data[0], (
        "Test file must be labeled (each sample needs an 'intent' field). "
        "Unlabeled JSON files are not supported."
    )

    # 包成 Dataset + DataLoader
    dataset = SeqClsDataset(data, vocab, intent2idx, args.max_len)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=dataset.collate_fn,
        shuffle=False,
    )

    # 載入 pretrained embedding
    embeddings = torch.load(args.cache_dir / "embeddings.pt")

    # 重建跟訓練一樣的模型
    model = SeqClassifier(
        embeddings,
        args.hidden_size,
        args.num_layers,
        args.dropout,
        args.bidirectional,
        dataset.num_classes,
        args.max_len,
    ).to(args.device)

    # 載入訓練好的 checkpoint
    ckpt = torch.load(args.ckpt_path, map_location=args.device)
    model.load_state_dict(ckpt)
    model.eval()  # 評估模式（關掉 dropout）

    # === TODO: inference loop，算 accuracy ===
    correct = 0
    total = 0
    with torch.no_grad():  # 推論不需要梯度
        for batch in tqdm(dataloader, desc="Test"):
            # 1. 從 batch dict 拿 features / labels，轉 tensor 送到 device
            features = torch.tensor(batch["features"]).to(args.device)
            labels = torch.tensor(batch["labels"]).to(args.device)

            # 2. Forward: 得到 logits (batch, num_class)
            logits = model(features)

            # 3. argmax 取最大機率的類別當預測
            preds = logits.argmax(dim=1)

            # 4. 累加預測對的數量 / 總樣本數
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total if total > 0 else 0.0
    print("Test Accuracy: {:.4f}  ({} / {})".format(acc, correct, total))


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "--test_file",
        type=Path,
        help="Path to a labeled test JSON file (must contain 'intent' in each sample).",
        required=True,
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        help="Directory to the preprocessed caches.",
        default="./cache/intent/",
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
