import json
import pickle
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict
from collections import Counter

import torch
from tqdm import trange, tqdm
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from seqeval.metrics import f1_score, accuracy_score, classification_report
from seqeval.scheme import IOB2

from model import SlottTagger
from dataset import SlotTagDataset
from utils import Vocab

TRAIN = "train"
DEV = "eval"
SPLITS = [TRAIN, DEV]


def main(args):
    # 載入 vocab
    with open(args.cache_dir / "vocab.pkl", "rb") as f:
        vocab: Vocab = pickle.load(f)

    # 載入 tag 對應表 (例如 'B-people' -> 3)
    tag_idx_path = args.cache_dir / "tag2idx.json"
    tag2idx: Dict[str, int] = json.loads(tag_idx_path.read_text())

    # 讀 train / eval json
    data_paths = {split: args.data_dir / f"{split}.json" for split in SPLITS}
    data = {split: json.loads(path.read_text())
            for split, path in data_paths.items()}
    datasets: Dict[str, SlotTagDataset] = {
        split: SlotTagDataset(split_data, vocab, tag2idx, args.max_len)
        for split, split_data in data.items()
    }

    # === TODO 1: DataLoader ===
    dataloader: Dict[str, DataLoader] = {
        TRAIN: DataLoader(
            datasets[TRAIN],
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=datasets[TRAIN].collate_fn,
        ),
        DEV: DataLoader(
            datasets[DEV],
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=datasets[DEV].collate_fn,
        ),
    }

    embeddings = torch.load(args.cache_dir / "embeddings.pt")
    num_classes = len(tag2idx)

    # === TODO 2: 建立模型 ===
    # 注意：SlottTagger 內部會自動把 num_class+1（多一個 PAD 類）
    # 所以這裡傳原始的 num_classes 進去就好
    model = SlottTagger(
        embeddings=embeddings,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        num_class=num_classes,
    ).to(args.device)

    # === TODO 3: optimizer + loss ===
    # Adam: 通用性高
    # CrossEntropyLoss: per-token 分類用這個
    #   為什麼不 ignore PAD 類？
    #   因為 dataset.py 把 PAD 位置的 tag 設成 num_classes（多出來的那一類），
    #   model 的最後一層有 num_class+1 個輸出，最後一類就是 PAD。
    #   讓 model 學「遇到 PAD 就輸出 PAD 類」反而能幫助 model 認識 sequence 邊界。
    #   如果要 ignore PAD，可以改成 ignore_index=num_classes（見 report Q3 可討論這個）。
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    train_acc_curve = []
    train_loss_curve = []
    eval_acc_curve = []
    eval_loss_curve = []

    for epoch in range(args.num_epoch):
        # --- Training loop ----------------------------------------------------
        model.train()
        train_correct = 0.0
        train_loss = 0.0
        print(f"\nEpoch: {epoch+1} / {args.num_epoch}")
        for train_data in tqdm(dataloader[TRAIN], desc="Train"):
            # === TODO 4: 一個訓練步驟 ===
            # 1. 拿資料、轉 tensor、送 device
            tokens = torch.tensor(train_data["tokens"]).to(args.device)
            tags = torch.tensor(train_data["tags"]).to(args.device)
            # tokens shape: (batch, seq_len)
            # tags   shape: (batch, seq_len)

            # 2. Forward
            # logits shape: (batch, num_class, seq_len)
            # 這是 CrossEntropyLoss 需要的格式：(N, C, d1)
            logits = model(tokens)

            # 3. Loss
            # CrossEntropyLoss 自動對 seq_len 維度算平均
            loss = criterion(logits, tags)

            # 4. Backward + step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 5. 統計 Joint Accuracy（整句全對才算 1 分）
            # logits.argmax(dim=1) 把 num_class 維度取 argmax
            # -> preds shape: (batch, seq_len)
            preds = logits.argmax(dim=1)
            # 對每個 sample 檢查「所有 token 預測都對」才算 correct
            # (preds == tags) shape: (batch, seq_len), bool
            # .all(dim=1) 對每個 sample 沿著 seq_len 檢查是否全對 -> (batch,) bool
            # .sum() 加總多少 sample 整句全對
            train_correct += (preds == tags).all(dim=1).sum().item()
            train_loss += loss.item()

        train_acc = train_correct / len(data[TRAIN])
        train_loss /= len(dataloader[TRAIN])

        # --- Evaluation loop --------------------------------------------------
        model.eval()
        eval_correct = 0.0
        eval_loss = 0.0
        token_acc = 0.0  # token-level 正確數
        token_num = 0.0  # token-level 總數
        y_true = []      # 給 seqeval 的 ground truth (list of list of str)
        y_pred = []      # 給 seqeval 的 prediction
        for eval_data in tqdm(dataloader[DEV], desc="Val"):
            with torch.no_grad():
                # === TODO 5: 一個評估步驟 ===
                tokens = torch.tensor(eval_data["tokens"]).to(args.device)
                tags = torch.tensor(eval_data["tags"]).to(args.device)
                lengths = eval_data["length"]  # list[int]，每個 sample 的原始長度

                # Forward
                logits = model(tokens)  # (batch, num_class, seq_len)
                loss = criterion(logits, tags)
                eval_loss += loss.item()

                # Per-token 預測
                preds = logits.argmax(dim=1)  # (batch, seq_len)

                # Joint accuracy: 整句全對
                eval_correct += (preds == tags).all(dim=1).sum().item()

                # 逐 sample 把 padding 裁掉，轉回字串 tag 給 seqeval
                preds_cpu = preds.cpu().numpy()
                tags_cpu = tags.cpu().numpy()
                for i, length in enumerate(lengths):
                    # 只看前 length 個 token，後面都是 padding
                    true_seq = [datasets[DEV].idx2label(int(tags_cpu[i][j]))
                                for j in range(length)]
                    pred_seq = [datasets[DEV].idx2label(int(preds_cpu[i][j]))
                                for j in range(length)]
                    y_true.append(true_seq)
                    y_pred.append(pred_seq)

                    # Token-level accuracy
                    for t, p in zip(true_seq, pred_seq):
                        token_num += 1
                        if t == p:
                            token_acc += 1

        eval_acc = eval_correct / len(data[DEV])
        eval_loss /= len(dataloader[DEV])

        print("Train ACC: {:.4f} Loss: {:.4f}".format(train_acc, train_loss))
        print("Val   Acc: {:.4f} Loss: {:.4f}".format(eval_acc, eval_loss))

        if eval_acc > best_acc:
            best_acc = eval_acc
            torch.save(model.state_dict(), args.ckpt_dir / 'best.ckpt')
            print('saving model with acc {:.4f}'.format(best_acc))

            # 只在 best epoch 印一次詳細 report（太常印會刷爆 terminal）
            print("-" * 50)
            cr = classification_report(y_true, y_pred, mode='strict', scheme=IOB2)
            print(cr)
            print("Joint ACC: {:.4f}".format(eval_acc))
            if token_num > 0:
                print("Token ACC: {:.4f}".format(token_acc / token_num))

        eval_acc_curve.append(eval_acc)
        eval_loss_curve.append(eval_loss)
        train_loss_curve.append(train_loss)
        train_acc_curve.append(train_acc)

        # 畫曲線
        plt.plot(eval_acc_curve)
        plt.plot(train_acc_curve)
        plt.legend(["eval", "train"])
        plt.title("acc")
        plt.xlabel("Epoch")
        plt.xticks([e for e in range(args.num_epoch) if e % 10 == 0])
        plt.savefig("curve_acc")
        plt.clf()

        plt.plot(eval_loss_curve)
        plt.plot(train_loss_curve)
        plt.legend(["eval", "train"])
        plt.title("loss")
        plt.xlabel("Epoch")
        plt.xticks([e for e in range(args.num_epoch) if e % 10 == 0])
        plt.savefig("curve_loss")
        plt.clf()

    print("best acc:", best_acc)


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=Path,
        help="Directory to the dataset.",
        default="./data/slot/",
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        help="Directory to the preprocessed caches.",
        default="./cache/slot/",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=Path,
        help="Directory to save the model file.",
        default="./ckpt/slot/",
    )

    # data
    parser.add_argument("--max_len", type=int, default=32)

    # model
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--bidirectional", type=bool, default=True)

    # optimizer
    parser.add_argument("--lr", type=float, default=3e-4)

    # data loader
    parser.add_argument("--batch_size", type=int, default=512)

    # training
    parser.add_argument(
        "--device", type=torch.device, help="cpu, cuda, cuda:0, cuda:1", default="cuda"
    )
    parser.add_argument("--num_epoch", type=int, default=200)

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    main(args)
