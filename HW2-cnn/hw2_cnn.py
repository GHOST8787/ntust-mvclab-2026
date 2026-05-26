"""
CIFAR-10 CNN Classification
NTUST MVC Lab - Week 3 Homework 2

執行方式:
    python hw2_cnn.py

目標: 打敗 baseline
    Accuracy: 0.6397, Precision: 0.6432, Recall: 0.6397, F1: 0.6385
"""

import os  # 處理路徑
import time  # 計算訓練時間
import numpy as np  # 數值運算
import matplotlib.pyplot as plt  # 畫圖 (loss 曲線、activations 可視化)

import torch  # PyTorch 主套件
import torch.nn as nn  # 神經網路 layer 定義在這裡
import torch.optim as optim  # Adam、SGD 等 optimizer
from torch.utils.data import DataLoader  # 把 dataset 包成可以 iterate 的 batch

import torchvision  # CIFAR-10 資料集在這裡
import torchvision.transforms as transforms  # 資料預處理（正規化、翻轉...）

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)  # 計算評估指標


# ==============================================================
# 1. 全域設定
# ==============================================================
SEED = 42  # 固定隨機種子，讓結果可以重現
BATCH_SIZE = 128  # 每次丟進模型的樣本數
NUM_EPOCHS = 20  # 訓練迴圈數
LEARNING_RATE = 0.001  # 學習率 (Adam 的預設值)
NUM_WORKERS = 2  # DataLoader 讀資料的子 process 數
DATA_DIR = './data'  # CIFAR-10 下載後存的位置
OUTPUT_DIR = './outputs'  # 結果（圖、模型）要存的地方

# CIFAR-10 的 10 個類別名稱
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']


# ==============================================================
# 2. 設定 device (自動偵測 GPU / CPU)
# ==============================================================
def get_device():
    """自動偵測可用的運算裝置。順序：CUDA GPU > Apple MPS > CPU"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'[Device] 使用 CUDA GPU: {torch.cuda.get_device_name(0)}')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print(f'[Device] 使用 Apple MPS (Mac M1/M2)')
    else:
        device = torch.device('cpu')
        print(f'[Device] 使用 CPU (訓練會比較慢，約 30-40 分鐘)')
    return device


# ==============================================================
# 3. 準備資料 (CIFAR-10)
# ==============================================================
def get_dataloaders():
    """建立 train / test 的 DataLoader。
    - Train: 做資料增強（隨機裁切、水平翻轉）以防 overfitting
    - Test: 只做正規化，不做增強
    - 兩者都用 CIFAR-10 的平均值/標準差正規化
    """
    # CIFAR-10 官方統計的 RGB 平均值與標準差（用來正規化）
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    # Train transform: 包含資料增強
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),  # 先 padding 再隨機裁切：增加平移不變性
        transforms.RandomHorizontalFlip(),  # 隨機水平翻轉：鏡像增廣
        transforms.ToTensor(),  # PIL -> Tensor，數值從 [0,255] 變 [0,1]
        transforms.Normalize(mean, std),  # 正規化到平均 0 附近，加快收斂
    ])

    # Test transform: 純乾淨資料、不做增強
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # 下載並載入 CIFAR-10 train set
    train_set = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=train_transform
    )
    # 下載並載入 CIFAR-10 test set
    test_set = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=test_transform
    )

    # DataLoader: train 要打亂順序、test 不用
    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    print(f'[Data] Train samples: {len(train_set)}, Test samples: {len(test_set)}')
    return train_loader, test_loader


# ==============================================================
# 4. 定義 CNN 模型 (3 層 Conv + BatchNorm + FC)
# ==============================================================
class CIFAR10CNN(nn.Module):
    """標準版 CNN:
    - Block 1: Conv(32) -> BN -> ReLU -> MaxPool
    - Block 2: Conv(64) -> BN -> ReLU -> MaxPool
    - Block 3: Conv(128) -> BN -> ReLU -> MaxPool
    - Flatten -> FC(256) -> Dropout -> FC(10)
    """

    def __init__(self, num_classes=10):
        super().__init__()  # 一定要呼叫父類別的 __init__

        # --- Block 1 ---
        # Conv2d(in_channels=3 RGB, out_channels=32, kernel=3, padding=1 保持尺寸)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        # BatchNorm: 對每個 channel 做正規化，加快訓練、提升穩定性
        self.bn1 = nn.BatchNorm2d(32)

        # --- Block 2 ---
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # --- Block 3 ---
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # --- 共用元件 ---
        # ReLU 激活函數 (in-place 省記憶體)
        self.relu = nn.ReLU(inplace=True)
        # 2x2 MaxPool: 每層 Block 都會讓寬高減半
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- Fully Connected ---
        # 經過 3 次 pool，32x32 -> 16x16 -> 8x8 -> 4x4
        # 所以 flatten 後的維度 = 128 * 4 * 4 = 2048
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        # Dropout: 訓練時隨機關閉 50% 神經元，防止 overfitting
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        """正向傳播。輸入 x 形狀: (batch, 3, 32, 32)"""
        # Block 1: 3x32x32 -> 32x32x32 -> 32x16x16 (pool 後)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        # Block 2: 32x16x16 -> 64x16x16 -> 64x8x8
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        # Block 3: 64x8x8 -> 128x8x8 -> 128x4x4
        x = self.pool(self.relu(self.bn3(self.conv3(x))))

        # Flatten: (batch, 128, 4, 4) -> (batch, 2048)
        x = x.view(x.size(0), -1)

        # FC1 + ReLU + Dropout
        x = self.relu(self.fc1(x))
        x = self.dropout(x)

        # FC2 輸出 logits (Softmax 由 CrossEntropyLoss 內建處理)
        x = self.fc2(x)
        return x


# ==============================================================
# 5. 訓練一個 epoch
# ==============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    """訓練一個 epoch、回傳平均 loss 與 accuracy。"""
    model.train()  # 設為訓練模式（啟用 dropout、BatchNorm 會用 batch 統計）
    total_loss = 0.0  # 累加 loss
    correct = 0  # 累加預測對的數量
    total = 0  # 累加總樣本數

    for images, labels in loader:
        # 把資料搬到 device（GPU 或 CPU）
        images = images.to(device)
        labels = labels.to(device)

        # 1. Forward
        outputs = model(images)
        # 2. Loss
        loss = criterion(outputs, labels)

        # 3. Backward
        optimizer.zero_grad()  # 先清掉上一輪累積的梯度
        loss.backward()  # 反向傳播算梯度
        # 4. Update
        optimizer.step()  # 依梯度更新參數

        # 統計
        total_loss += loss.item() * images.size(0)  # 乘 batch size 還原總 loss
        _, predicted = outputs.max(1)  # 取最大 logit 作為預測類別
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ==============================================================
# 6. 評估模型
# ==============================================================
@torch.no_grad()  # 評估不需要計算梯度，省記憶體
def evaluate(model, loader, criterion, device):
    """評估模型、回傳 loss、accuracy、所有預測、所有真實標籤。"""
    model.eval()  # 評估模式（關閉 dropout、BatchNorm 用 running statistics）
    total_loss = 0.0
    all_preds = []  # 收集所有 batch 的預測
    all_labels = []  # 收集所有 batch 的真實標籤

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    avg_loss = total_loss / len(all_labels)
    accuracy = accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy, all_preds, all_labels


# ==============================================================
# 7. Activations 可視化（作業 README 要求）
# ==============================================================
@torch.no_grad()
def visualize_activations(model, loader, device, save_path):
    """抓一張測試影像、跑過 conv1 / conv2 / conv3，畫出每層的 feature map。"""
    model.eval()

    # 取第一個 batch 的第一張圖
    images, labels = next(iter(loader))
    img = images[0:1].to(device)  # 只取一張，保持 batch 維度
    true_label = CLASS_NAMES[labels[0].item()]

    # 手動跑 forward 前面幾層，收集每層的 activation
    act1 = model.relu(model.bn1(model.conv1(img)))  # (1, 32, 32, 32)
    act2 = model.relu(model.bn2(model.conv2(model.pool(act1))))  # (1, 64, 16, 16)
    act3 = model.relu(model.bn3(model.conv3(model.pool(act2))))  # (1, 128, 8, 8)

    # 把原圖反正規化、轉回可顯示的格式
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])
    orig = img[0].cpu().numpy().transpose(1, 2, 0)  # (3,32,32) -> (32,32,3)
    orig = np.clip(orig * std + mean, 0, 1)

    # 畫出: 原圖 + 3 層每層前 8 個 filter
    fig, axes = plt.subplots(4, 8, figsize=(14, 7))

    # 第 0 列: 原圖放左邊第一格，其餘關閉
    axes[0, 0].imshow(orig)
    axes[0, 0].set_title(f'Input: {true_label}', fontsize=10)
    axes[0, 0].axis('off')
    for j in range(1, 8):
        axes[0, j].axis('off')

    # 第 1~3 列: 依序是 conv1、conv2、conv3 的前 8 個 channel
    layer_acts = [act1, act2, act3]
    layer_names = ['Conv1 (32ch, 32x32)', 'Conv2 (64ch, 16x16)', 'Conv3 (128ch, 8x8)']
    for row, (act, name) in enumerate(zip(layer_acts, layer_names), start=1):
        act_np = act[0].cpu().numpy()  # (C, H, W)
        for col in range(8):
            axes[row, col].imshow(act_np[col], cmap='viridis')
            axes[row, col].axis('off')
            # 用 title 顯示層名稱（放在第一張上），axis=off 不會影響 title
            if col == 0:
                axes[row, col].set_title(name, fontsize=9, loc='left', pad=2)

    plt.suptitle('CNN Activations Visualization', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'[Save] Activations 可視化已存到 {save_path}')


# ==============================================================
# 8. 畫 loss / accuracy 曲線
# ==============================================================
def plot_curves(history, save_path):
    """畫出訓練過程的 loss 與 accuracy 曲線。"""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Loss 曲線
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['test_loss'], 'r-', label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy 曲線
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    ax2.plot(epochs, history['test_acc'], 'r-', label='Test Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'[Save] 訓練曲線已存到 {save_path}')


# ==============================================================
# 9. 主程式入口
# ==============================================================
def main():
    # 建立輸出資料夾
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 固定隨機種子（可重現）
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # 準備 device、資料、模型
    device = get_device()
    train_loader, test_loader = get_dataloaders()

    model = CIFAR10CNN(num_classes=10).to(device)
    # 印出模型總參數量
    total_params = sum(p.numel() for p in model.parameters())
    print(f'[Model] 總參數量: {total_params:,}')

    # Loss function (內建 Softmax)
    criterion = nn.CrossEntropyLoss()
    # Adam optimizer (自動調整每個參數的學習率)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Learning rate scheduler: 每 10 個 epoch 把 lr 減半
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # 訓練紀錄
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    best_acc = 0.0  # 追蹤最好成績
    best_model_path = os.path.join(OUTPUT_DIR, 'best_model.pth')

    print(f'\n[Train] 開始訓練 {NUM_EPOCHS} epochs\n')
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        # 訓練一個 epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        # 評估
        test_loss, test_acc, _, _ = evaluate(
            model, test_loader, criterion, device
        )
        # 更新 lr
        scheduler.step()

        # 紀錄
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        elapsed = time.time() - t0
        print(f'Epoch {epoch:2d}/{NUM_EPOCHS} | '
              f'Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | '
              f'Test Loss: {test_loss:.4f}, Acc: {test_acc:.4f} | '
              f'Time: {elapsed:.1f}s')

        # 儲存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), best_model_path)

    total_time = time.time() - start_time
    print(f'\n[Train] 訓練完成，總耗時: {total_time:.1f}s ({total_time/60:.1f} 分鐘)')
    print(f'[Train] 最佳 Test Accuracy: {best_acc:.4f}')

    # 載入最佳模型做最終評估
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    _, final_acc, y_pred, y_true = evaluate(model, test_loader, criterion, device)

    # 計算完整指標（macro 平均 = 每個類別給同等權重）
    # macro 適合類別數相等的 CIFAR-10
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    print('\n================ 最終評估 ================')
    print(f'Accuracy:  {final_acc:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall:    {recall:.4f}')
    print(f'F1-Score:  {f1:.4f}')
    print('=========================================')

    # 跟 baseline 比較
    baseline = {'acc': 0.6397, 'prec': 0.6432, 'rec': 0.6397, 'f1': 0.6385}
    print(f'\nBaseline: Acc {baseline["acc"]}, Prec {baseline["prec"]}, '
          f'Rec {baseline["rec"]}, F1 {baseline["f1"]}')
    passed = (final_acc > baseline['acc'] and precision > baseline['prec']
              and recall > baseline['rec'] and f1 > baseline['f1'])
    print(f'>>> {"通過 baseline" if passed else "未通過 baseline"} <<<\n')

    # 完整 classification report
    print('Per-class report:')
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    # 畫圖
    plot_curves(history, os.path.join(OUTPUT_DIR, 'training_curves.png'))
    visualize_activations(model, test_loader, device,
                          os.path.join(OUTPUT_DIR, 'activations.png'))

    # 存最終結果為文字檔 (給 README 用)
    with open(os.path.join(OUTPUT_DIR, 'metrics.txt'), 'w', encoding='utf-8') as f:
        f.write(f'Accuracy:  {final_acc:.4f}\n')
        f.write(f'Precision: {precision:.4f}\n')
        f.write(f'Recall:    {recall:.4f}\n')
        f.write(f'F1-Score:  {f1:.4f}\n')
        f.write(f'\nPer-class:\n')
        f.write(classification_report(y_true, y_pred,
                                      target_names=CLASS_NAMES, digits=4))
    print(f'[Save] 指標已存到 {OUTPUT_DIR}/metrics.txt')


if __name__ == '__main__':
    main()
