from __future__ import annotations

import argparse
import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from AFD import conv_AFD, component_AFD


@dataclass
class Config:
    window_size: int = 32
    n_imfs: int = 6
    hidden_size: int = 64
    lstm_layers: int = 2
    attention_heads: int = 4
    dropout: float = 0.2
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-3
    train_ratio: float = 0.8
    seed: int = 42


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def afd_decompose(
    signal: np.ndarray,
    n_imfs: int,
    magnitude_points: int = 20,
    phase_points: Optional[int] = None,
) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    if len(x) < 4:
        raise ValueError("时间序列长度至少需要 4 个点")
    if n_imfs < 1:
        raise ValueError("n_imfs 必须大于 0")
    if magnitude_points < 2:
        raise ValueError("magnitude_points 必须至少为 2")

    if phase_points is None:
        phase_points = len(x)
    if phase_points < 2:
        raise ValueError("phase_points 必须至少为 2")

    state, an, coef, t = conv_AFD(
        x,
        max_level=n_imfs - 1,
        M=magnitude_points,
        L=phase_points,
    )
    if state != 1:
        raise RuntimeError("conv_AFD 分解失败，请检查输入信号或 AFD 参数")

    _, _, components = component_AFD(an, coef, t)
    imfs = np.real(np.asarray(components)).T

    if imfs.shape != (len(x), n_imfs):
        raise RuntimeError(
            f"AFD 输出形状异常：期望 {(len(x), n_imfs)}，实际 {imfs.shape}"
        )
    return imfs.astype(np.float32)


def load_excel_data(
    excel_path: str,
    sheet_name: str | int = 0,
    date_column: str = "date",
) -> Tuple[pd.DataFrame, List[str]]:
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    if date_column not in df.columns:
        raise ValueError(f"Excel 中找不到日期列 '{date_column}'，可用列：{list(df.columns)}")

    series_columns = []
    for col in df.columns:
        if col == date_column:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() > 0:
            df[col] = numeric
            series_columns.append(str(col))

    if not series_columns:
        raise ValueError("Excel 中没有找到数值型时间序列列")
    if df[series_columns].isna().any().any():
        raise ValueError("时间序列列包含空值，请先补齐或清理 Excel 数据")
    return df, series_columns


def make_windows(imfs: np.ndarray, target: np.ndarray, window_size: int) -> Tuple[Tensor, Tensor]:
    xs, ys = [], []
    for end in range(window_size, len(imfs)):
        xs.append(imfs[end - window_size:end])
        ys.append(target[end])
    if not xs:
        raise ValueError("数据长度必须大于 window_size")
    return (
        torch.tensor(np.asarray(xs), dtype=torch.float32),
        torch.tensor(np.asarray(ys), dtype=torch.float32).view(-1, 1),
    )


def build_training_samples(
    df: pd.DataFrame,
    series_columns: List[str],
    train_end: int,
    cfg: Config,
    afd_m: int,
    afd_l: Optional[int],
) -> Tuple[Tensor, Tensor, Dict[str, MinMaxScaler]]:
    all_x, all_y = [], []
    scalers: Dict[str, MinMaxScaler] = {}

    for column in series_columns:
        values = df[column].to_numpy(dtype=np.float64)
        train_values = values[:train_end]
        scaler = MinMaxScaler()
        train_scaled = scaler.fit_transform(train_values.reshape(-1, 1)).reshape(-1)
        scalers[column] = scaler

        print(f"训练数据 AFD 分解: {column}")
        imfs = afd_decompose(
            train_scaled,
            cfg.n_imfs,
            magnitude_points=afd_m,
            phase_points=afd_l,
        )
        x, y = make_windows(imfs, train_scaled, cfg.window_size)
        all_x.append(x)
        all_y.append(y)

    return torch.cat(all_x, dim=0), torch.cat(all_y, dim=0), scalers


@torch.no_grad()
def recursive_forecast_column(
    model: nn.Module,
    train_values: np.ndarray,
    horizon: int,
    scaler: MinMaxScaler,
    cfg: Config,
    device: torch.device,
    afd_m: int,
    afd_l: Optional[int],
    first_step_override: Optional[int] = None,
) -> np.ndarray:
    model.eval()
    history = np.asarray(train_values, dtype=np.float64).copy()
    predictions = []

    for step in range(horizon):
        if step == 0 and first_step_override is not None:
            predicted_integer = int(first_step_override)
            predictions.append(predicted_integer)
            history = np.append(history, predicted_integer)
            print(f"  第 1 步使用外部指定值: {predicted_integer}")
            continue

        history_scaled = scaler.transform(history.reshape(-1, 1)).reshape(-1)
        current_imfs = afd_decompose(
            history_scaled,
            cfg.n_imfs,
            magnitude_points=afd_m,
            phase_points=afd_l,
        )
        if len(current_imfs) < cfg.window_size:
            raise ValueError("训练数据长度必须大于 window_size")

        x = torch.tensor(
            current_imfs[-cfg.window_size:][None, :, :],
            dtype=torch.float32,
            device=device,
        )
        predicted_scaled = model(x).cpu().numpy().reshape(-1, 1)
        predicted_value = float(scaler.inverse_transform(predicted_scaled)[0, 0])
        predicted_integer = int(np.rint(predicted_value))
        predictions.append(predicted_integer)
        history = np.append(history, predicted_integer)

        if (step + 1) % 10 == 0 or step == 0 or step + 1 == horizon:
            print(f"  已预测 {step + 1}/{horizon} 个点")

    return np.asarray(predictions, dtype=np.int64)


@torch.no_grad()
def lstm_precheck_forecast(
    model: nn.Module,
    train_values: np.ndarray,
    scaler: MinMaxScaler,
    cfg: Config,
    device: torch.device,
    afd_m: int,
    afd_l: Optional[int],
) -> Tuple[int, float]:

    model.eval()
    history_scaled = scaler.transform(
        np.asarray(train_values, dtype=np.float64).reshape(-1, 1)
    ).reshape(-1)
    current_imfs = afd_decompose(
        history_scaled,
        cfg.n_imfs,
        magnitude_points=afd_m,
        phase_points=afd_l,
    )
    if len(current_imfs) < cfg.window_size:
        raise ValueError("训练数据长度必须大于 window_size")

    x = torch.tensor(
        current_imfs[-cfg.window_size:][None, :, :],
        dtype=torch.float32,
        device=device,
    )
    pred_scaled = model.forward_lstm_only(x).cpu().numpy().reshape(-1, 1)
    pred_value = float(scaler.inverse_transform(pred_scaled)[0, 0])
    return int(np.rint(pred_value)), pred_value


@torch.no_grad()
def compare_first_step_and_pick(
    model: nn.Module,
    train_values: np.ndarray,
    scaler: MinMaxScaler,
    cfg: Config,
    device: torch.device,
    afd_m: int,
    afd_l: Optional[int],
) -> Dict[str, float]:

    model.eval()
    values = np.asarray(train_values, dtype=np.float64)
    if len(values) < cfg.window_size + 1:
        raise ValueError("训练数据长度必须大于 window_size + 1")

    holdout_input = values[-(cfg.window_size + 1):-1]  # 前 window_size 个
    holdout_true = float(values[-1])                   # 最后 1 个作为真值

    history_scaled = scaler.transform(holdout_input.reshape(-1, 1)).reshape(-1)
    imfs = afd_decompose(
        history_scaled,
        cfg.n_imfs,
        magnitude_points=afd_m,
        phase_points=afd_l,
    )
    if len(imfs) < cfg.window_size:
        raise ValueError("构造的 IMF 长度不足 window_size")

    x = torch.tensor(
        imfs[-cfg.window_size:][None, :, :],
        dtype=torch.float32,
        device=device,
    )

    lstm_scaled = model.forward_lstm_only(x).cpu().numpy().reshape(-1, 1)
    lstm_pred = float(scaler.inverse_transform(lstm_scaled)[0, 0])

    fused_scaled = model(x).cpu().numpy().reshape(-1, 1)
    fused_pred = float(scaler.inverse_transform(fused_scaled)[0, 0])

    return {
        "lstm_err": abs(lstm_pred - holdout_true),
        "fused_err": abs(fused_pred - holdout_true),
        "lstm_pred": lstm_pred,
        "fused_pred": fused_pred,
        "holdout_true": holdout_true,
    }

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pe[:, : x.size(1)]


class AFDLSTMAttentionModel(nn.Module):

    def __init__(self, n_imfs: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size

        # IMF -> LSTM Model -> Prediction
        self.lstm = nn.LSTM(
            input_size=n_imfs,
            hidden_size=h,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.lstm_prediction = nn.Sequential(
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h, h),
        )
        # LSTM 分支独立输出头（用于预检/对比）
        self.lstm_only_head = nn.Linear(h, 1)

        # Positional Encoding -> Multi-head Self-attention
        self.input_projection = nn.Linear(n_imfs, h)
        self.positional_encoding = PositionalEncoding(h, max_len=cfg.window_size)
        self.self_attention = nn.MultiheadAttention(
            embed_dim=h,
            num_heads=cfg.attention_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(h)
        self.attention_fc = nn.Sequential(
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )

        # 两条支路融合后输出
        self.output_layer = nn.Sequential(
            nn.Linear(h * 2, h),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(h, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: [batch, window, n_imfs]
        lstm_out, _ = self.lstm(x)
        lstm_feature = self.lstm_prediction(lstm_out[:, -1, :])

        attention_input = self.input_projection(x)
        attention_input = self.positional_encoding(attention_input)
        attended, _ = self.self_attention(attention_input, attention_input, attention_input, need_weights=False)
        attended = self.attention_norm(attended + attention_input)
        attention_feature = self.attention_fc(attended[:, -1, :])

        fused = torch.cat([lstm_feature, attention_feature], dim=-1)
        return self.output_layer(fused)

    def forward_lstm_only(self, x: Tensor) -> Tensor:
        lstm_out, _ = self.lstm(x)
        lstm_feature = self.lstm_prediction(lstm_out[:, -1, :])
        return self.lstm_only_head(lstm_feature)

def train_model(model: nn.Module, train_loader: DataLoader, cfg: Config, device: torch.device) -> nn.Module:
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            prediction = model(xb)
            loss = criterion(prediction, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)

        epoch_loss = total_loss / len(train_loader.dataset)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            print(f"Epoch {epoch:03d}/{cfg.epochs} | train MSE: {epoch_loss:.6f}")

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = []
    for xb, _ in loader:
        outputs.append(model(xb.to(device)).cpu().numpy())
    return np.concatenate(outputs).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Excel 多列时间序列：前 70% 训练，后 30% 递归预测（方案 B：LSTM 播种 + 融合模型择一）"
    )
    parser.add_argument(
        "--excel",
        type=str,
        default="/home/ubuntu/upload/all_data.xlsx",
        help="输入 Excel 文件路径",
    )
    parser.add_argument("--sheet", default=0, help="工作表名称或索引，默认第一个工作表")
    parser.add_argument("--date-column", default="date", help="日期列名")
    parser.add_argument(
        "--train-ratio", type=float, default=0.70, help="每列训练数据比例，默认 0.70"
    )
    parser.add_argument("--output", type=str, default="prediction_result.xlsx")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--n-imfs", type=int, default=6)
    parser.add_argument("--afd-m", type=int, default=10, help="conv_AFD 的幅值搜索字典大小 M")
    parser.add_argument(
        "--afd-l",
        type=int,
        default=None,
        help="conv_AFD 的相位搜索字典大小 L，默认使用当前序列长度",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.train_ratio < 1:
        raise ValueError("--train-ratio 必须在 0 和 1 之间")

    cfg = Config(
        epochs=args.epochs,
        window_size=args.window_size,
        n_imfs=args.n_imfs,
        seed=args.seed,
    )
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    df, series_columns = load_excel_data(args.excel, args.sheet, args.date_column)
    n_rows = len(df)
    train_end = int(n_rows * args.train_ratio)
    horizon = n_rows - train_end
    if train_end <= cfg.window_size + 1:
        raise ValueError("前 70% 数据太短，请减小 window_size 或提供更多数据")

    print(
        f"Excel 数据: {n_rows} 行, {len(series_columns)} 个序列；"
        f"训练行数: {train_end}, 预测行数: {horizon}"
    )

    x_train, y_train, scalers = build_training_samples(
        df,
        series_columns,
        train_end,
        cfg,
        afd_m=args.afd_m,
        afd_l=args.afd_l,
    )
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    model = AFDLSTMAttentionModel(cfg.n_imfs, cfg).to(device)
    model = train_model(model, train_loader, cfg, device)

    result = pd.DataFrame({args.date_column: df[args.date_column]})
    metrics = []

    for column in series_columns:
        print(f"\n开始预测: {column}")
        values = df[column].to_numpy(dtype=np.float64)
        train_values = values[:train_end]

        lstm_int_pred, lstm_float_pred = lstm_precheck_forecast(
            model=model,
            train_values=train_values,
            scaler=scalers[column],
            cfg=cfg,
            device=device,
            afd_m=args.afd_m,
            afd_l=args.afd_l,
        )
        print(
            f"  [LSTM 预检] 下一步预测: {lstm_int_pred} "
            f"(浮点值 {lstm_float_pred:.4f})"
        )

        cmp = compare_first_step_and_pick(
            model=model,
            train_values=train_values,
            scaler=scalers[column],
            cfg=cfg,
            device=device,
            afd_m=args.afd_m,
            afd_l=args.afd_l,
        )
        prefer_lstm = cmp["lstm_err"] < cmp["fused_err"]
        print(
            f"  [对比] LSTM err={cmp['lstm_err']:.4f}, "
            f"Fused err={cmp['fused_err']:.4f} -> "
            f"选择 {'LSTM' if prefer_lstm else 'Fused'} 播种"
        )

        print("  [序列 1] 纯融合模型递归")
        preds_fused = recursive_forecast_column(
            model=model,
            train_values=train_values,
            horizon=horizon,
            scaler=scalers[column],
            cfg=cfg,
            device=device,
            afd_m=args.afd_m,
            afd_l=args.afd_l,
        )

        print("  [序列 2] LSTM 播种递归")
        preds_lstm_seeded = recursive_forecast_column(
            model=model,
            train_values=train_values,
            horizon=horizon,
            scaler=scalers[column],
            cfg=cfg,
            device=device,
            afd_m=args.afd_m,
            afd_l=args.afd_l,
            first_step_override=lstm_int_pred,
        )

        predictions = preds_lstm_seeded if prefer_lstm else preds_fused
        chosen = "LSTM_seeded" if prefer_lstm else "Fused"
        print(f"  [取最优] 采用 {chosen} 序列")

        result[column] = pd.Series(pd.array([pd.NA] * n_rows, dtype="Int64"))
        result.loc[: train_end - 1, column] = np.rint(values[:train_end]).astype(np.int64)
        result.loc[train_end:, column] = predictions

        actual_test = values[train_end:]
        mae = float(np.mean(np.abs(actual_test - predictions)))
        rmse = float(np.sqrt(np.mean((actual_test - predictions) ** 2)))
        metrics.append({
            "column": column,
            "MAE": mae,
            "RMSE": rmse,
            "chosen_source": chosen,
            "lstm_holdout_err": cmp["lstm_err"],
            "fused_holdout_err": cmp["fused_err"],
            "lstm_first_pred": lstm_int_pred,
            "fused_first_pred": int(preds_fused[0]),
            "lstm_seeded_first_pred": int(preds_lstm_seeded[0]),
        })

    metrics_df = pd.DataFrame(metrics)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        result.to_excel(writer, sheet_name="Predictions", index=False)
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)

    print(f"\n预测结果已保存到: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()