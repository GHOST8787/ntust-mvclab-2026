import json
import pickle
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict

import torch
from tqdm import trange, tqdm
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from model import SeqClassifier
from dataset import SeqClsDataset
from utils import Vocab

TRAIN = "train"
DEV = "eval"
SPLITS = [TRAIN, DEV]


def main(args):
    # 載入前處理過的 vocab（token -> id 對應表）
    with open(args.cache_dir / "vocab.pkl", "rb") as f:
        vocab: Vocab = pickle.load(f)

    # 載入 intent 字串到 int id 的對應表
    intent_idx_path = args.cache_dir / "intent2idx.json"
    intent2idx: Dict[str, int] = json.loads(intent_idx_path.read_text())

    # 讀入 train / eval 兩個 split 的原始 json 資料
    data_paths = {split: args.data_dir / f"{split}.json" for split in SPLITS}
    data = {split: json.loads(path.read_text()) for split, path in data_paths.items()}

    # 包成 Dataset
    datasets: Dict[str, SeqClsDataset] = {
        split: SeqClsDataset(split_data, vocab, intent2idx, args.max_len)
        for split, split_data in data.items()
    }

    # === TODO 1: 建立 DataLoader ===
    # train 要 shuffle，eval 不用
    # 兩個都用 dataset.collate_fn 做 padding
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

    # 載入預訓練的詞向量矩陣 (vocab_size, 300)
    embeddings = torch.load(args.cache_dir / "embeddings.pt")

    num_classes = len(intent2idx)

    # === TODO 2: 建立模型並移到 device ===
    model = SeqClassifier(
        embeddings=embeddings,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
        num_class=num_classes,
        sequence_length=args.max_len,
    ).to(args.device)

    # === TODO 3: 選 optimizer 和 loss function ===
    # Adam: 自動調整每個參數的學習率，適合多數任務
    # CrossEntropyLoss: 多分類標準選擇，內建 Softmax
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    train_acc_curve = []
    train_loss_curve = []
    eval_acc_curve = []
    eval_loss_curve = []

    for epoch in range(args.num_epoch):
        # --- Training loop ----------------------------------------------------
        model.train()  # 訓練模式：啟用 dropout
        train_correct = 0.0
        train_loss = 0.0
        print(f"\nEpoch: {epoch+1} / {args.num_epoch}")
        for train_data in tqdm(dataloader[TRAIN], desc="Train"):
            # === TODO 4: 一個訓練步驟 ===
            # 1. 從 train_data 拿 features / labels，轉 tensor + 移到 device
            features = torch.tensor(train_data["features"]).to(args.device)
            labels = torch.tensor(train_data["labels"]).to(args.device)

            # 2. Forward: 得到 logits (batch, num_class)
            logits = model(features)

            # 3. 算 loss
            loss = criterion(logits, labels)

            # 4. Backward + update
            optimizer.zero_grad()  # 清掉上一輪的梯度
            loss.backward()         # 反向傳播算梯度
            optimizer.step()        # 更新參數

            # 5. 累加統計
            # argmax 取每個 sample 預測的類別
            preds = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_loss += loss.item()

        # 算這個 epoch 的平均指標
        train_acc = train_correct / len(data[TRAIN])
        train_loss /= len(dataloader[TRAIN])

        # --- Evaluation loop --------------------------------------------------
        model.eval()  # 評估模式：關掉 dropout
        eval_correct = 0.0
        eval_loss = 0.0
        for eval_data in tqdm(dataloader[DEV], desc="Val"):
            with torch.no_grad():  # eval 不算梯度，省記憶體
                # === TODO 5: 一個評估步驟 ===
                # 跟訓練步驟幾乎一樣，但不做 backward / step
                features = torch.tensor(eval_data["features"]).to(args.device)
                labels = torch.tensor(eval_data["labels"]).to(args.device)

                logits = model(features)
                loss = criterion(logits, labels)

                preds = logits.argmax(dim=1)
                eval_correct += (preds == labels).sum().item()
                eval_loss += loss.item()

        eval_acc = eval_correct / len(data[DEV])
        eval_loss /= len(dataloader[DEV])

        # 紀錄曲線
        eval_acc_curve.append(eval_acc)
        eval_loss_curve.append(eval_loss)
        train_loss_curve.append(train_loss)
        train_acc_curve.append(train_acc)

        print("Train ACC: {:.4f} Loss: {:.4f}".format(train_acc, train_loss))
        print("Val   ACC: {:.4f} Loss: {:.4f}".format(eval_acc, eval_loss))

        # 只在 val acc 變更好時才存模型
        if eval_acc > best_acc:
            best_acc = eval_acc
            torch.save(model.state_dict(), args.ckpt_dir / 'best.ckpt')
            print('saving model with acc {:.4f}'.format(best_acc))

        # 畫 accuracy 曲線
        plt.plot(eval_acc_curve)
        plt.plot(train_acc_curve)
        plt.legend(["eval", "train"])
        plt.title("acc")
        plt.xlabel("Epoch")
        plt.xticks([e for e in range(args.num_epoch) if e % 10 == 0])
        plt.savefig("curve_acc")
        plt.clf()

        # 畫 loss 曲線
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
        default="./data/intent/",
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        help="Directory to the preprocessed caches.",
        default="./cache/intent/",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=Path,
        help="Directory to save the model file.",
        default="./ckpt/intent/",
    )

    # data
    parser.add_argument("--max_len", type=int, default=32)

    # model
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--bidirectional", type=bool, default=True)

    # optimizer
    parser.add_argument("--lr", type=float, default=1e-3)

    # data loader
    parser.add_argument("--batch_size", type=int, default=512)

    # training
    parser.add_argument(
        "--device", type=torch.device, help="cpu, cuda, cuda:0, cuda:1", default="cuda"
    )
    parser.add_argument("--num_epoch", type=int, default=100)

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    main(args)
