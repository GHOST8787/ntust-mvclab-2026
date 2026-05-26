from typing import Dict

import torch
import torch.nn as nn


class SeqClassifier(torch.nn.Module):
    """Sentence-level intent classifier (many-to-one)。

    架構:
        token_ids -> Embedding -> BiLSTM -> 取最後一個時間步 -> Linear -> num_class logits

    Args:
        embeddings:       預訓練詞向量 tensor，shape = (vocab_size, 300)
        hidden_size:      LSTM 的 hidden 維度
        num_layers:       LSTM 疊幾層
        dropout:          LSTM 層間 dropout
        bidirectional:    是否用雙向 LSTM
        num_class:        意圖類別數
        sequence_length:  最大 padded 長度（這個作業沒用到，但 __init__ 簽名要保留）
    """

    def __init__(
        self,
        embeddings: torch.tensor,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool,
        num_class: int,
        sequence_length: int,
    ) -> None:
        super(SeqClassifier, self).__init__()

        # 存下超參數，forward 和 encoder_output_size 會用到
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seq_len = sequence_length
        self.D = 2 if bidirectional else 1  # 方向數：雙向=2、單向=1
        self.num_class = num_class
        self.input_size = embeddings.shape[1]  # 詞向量維度 = 300

        # 1. Embedding 層：從預訓練 GloVe 初始化
        #    freeze=False 代表訓練時可以繼續微調這些 embedding（比固定住效果好）
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=False)

        # 2. LSTM encoder
        #    batch_first=True 代表輸入 tensor 的第一個維度是 batch（不是 seq_len）
        #    這樣比較好處理：input shape = (batch, seq_len, input_size)
        self.lstm = nn.LSTM(
            input_size=self.input_size,      # 300 (GloVe 維度)
            hidden_size=hidden_size,         # 128 (預設)
            num_layers=num_layers,           # 2 (預設)
            dropout=dropout,                 # 層間 dropout
            bidirectional=bidirectional,     # True 的話會有前向+後向
            batch_first=True,
        )

        # 3. 分類頭：從 encoder 輸出 -> num_class logits
        #    encoder_output_size = hidden_size * D（bidirectional 時是 2 倍）
        self.classifier = nn.Sequential(
            nn.Linear(self.encoder_output_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_class),
        )

    @property
    def encoder_output_size(self) -> int:
        """分類頭要吃的維度大小。
        
        我們採用「取最後一個時間步」的做法，不 flatten 整段序列。
        所以輸出維度 = hidden_size * D（雙向時是 hidden_size * 2）。
        """
        return self.hidden_size * self.D

    def forward(self, batch) -> torch.Tensor:
        """
        Args:
            batch: LongTensor，shape = (batch_size, seq_len)，裡面是 token id

        Returns:
            logits，shape = (batch_size, num_class)
        """
        # 1. Embedding lookup: (batch, seq_len) -> (batch, seq_len, 300)
        embed = self.embedding(batch)

        # 2. 過 LSTM
        #    output shape: (batch, seq_len, hidden_size * D)
        #        每個時間步的 hidden state（雙向已拼接）
        #    (h_n, c_n): 最後時間步的 hidden / cell state，暫時用不到
        output, (h_n, c_n) = self.lstm(embed)

        # 3. 取「最後一個時間步」當作整句的總結
        #    output[:, -1, :] shape: (batch, hidden_size * D)
        #    直覺：LSTM 從左讀到右，最後一個時間步已經看過整句話
        last_hidden = output[:, -1, :]

        # 4. 過分類頭
        #    shape: (batch, num_class)
        logits = self.classifier(last_hidden)

        return logits


class SlottTagger(torch.nn.Module):
    """Per-token slot tagger (many-to-many BIO tagging)。

    架構:
        token_ids -> Embedding -> BiLSTM -> 每個時間步都 Linear -> (batch, num_class, seq_len)

    Args:
        embeddings:    預訓練詞向量
        hidden_size:   LSTM hidden 維度
        num_layers:    LSTM 層數
        dropout:       dropout 率
        bidirectional: 是否雙向
        num_class:     BIO tag 類別數（注意：__init__ 裡會 +1 當作 PAD 類）
    """

    def __init__(
        self,
        embeddings: torch.tensor,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool,
        num_class: int,
    ) -> None:
        super(SlottTagger, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.D = 2 if bidirectional else 1
        self.input_size = embeddings.shape[1]
        # 多加一類給 padding 位置（跟 dataset.py 的 PAD tag id 對上）
        self.num_class = num_class + 1

        # 1. Embedding（和 Intent 模型一樣）
        self.embedding = nn.Embedding.from_pretrained(embeddings, freeze=False)

        # 2. LSTM encoder（和 Intent 模型一樣）
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            batch_first=True,
        )

        # 3. Per-token 分類頭：對「每個時間步」都預測一個 tag
        #    輸入: hidden_size * D（每個時間步的 hidden）
        #    輸出: num_class（每個 tag 的 logit）
        #    這裡故意用 Sequential 加一層 hidden，讓分類能力強一點
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * self.D, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, self.num_class),
        )

    def forward(self, batch) -> torch.Tensor:
        """
        Args:
            batch: LongTensor，shape = (batch_size, seq_len)

        Returns:
            logits，shape = (batch_size, num_class, seq_len)
            注意：這是 CrossEntropyLoss 要求的形狀
            （標準格式是 (N, C, d1, d2, ...)，C 擺在第二維）
        """
        # 1. Embedding lookup
        embed = self.embedding(batch)  # (batch, seq_len, 300)

        # 2. BiLSTM
        output, (h_n, c_n) = self.lstm(embed)
        # output shape: (batch, seq_len, hidden_size * D)

        # 3. Per-token 分類：對每個時間步的 hidden 都丟進 classifier
        #    Linear 會自動在最後一個維度做運算，不用寫 for 迴圈
        #    輸出 shape: (batch, seq_len, num_class)
        logits = self.classifier(output)

        # 4. 把 num_class 維度換到第二個位置
        #    CrossEntropyLoss 預期 input shape = (N, C, ...)，labels shape = (N, ...)
        #    所以要從 (batch, seq_len, num_class) -> (batch, num_class, seq_len)
        logits = logits.permute(0, 2, 1)

        return logits
