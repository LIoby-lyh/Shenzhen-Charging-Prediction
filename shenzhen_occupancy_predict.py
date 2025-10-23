# -*- coding: utf-8 -*-
"""
Shenzhen 充电桩时空需求预测 (已根据数据样本完全修正)

依赖：pandas numpy scikit-learn matplotlib seaborn joblib
"""
from tqdm import tqdm

tqdm.pandas()
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error as mape, mean_squared_error as mse
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 0. 路径配置（请改成您本地的路径）
# ---!!! 重要：请确保此路径正确 !!!---
DATA_DIR = r"C:\Users\lioby\Desktop\RGZNSJ\Tesla\datasets"  # 请将这里替换成您的文件路径
# ----------------------------------------------------------------------------

try:
    os.chdir(DATA_DIR)
except FileNotFoundError:
    print(f"错误：找不到路径 '{DATA_DIR}'。请确保路径配置正确。")
    exit()

# 1. 读取原始表
print("--- 1. 开始读取和预处理数据 ---")
adj = pd.read_csv("adj.csv")
info = pd.read_csv("information.csv")
occ = pd.read_csv("occupancy.csv")
price = pd.read_csv("price.csv")
time_raw = pd.read_csv("time.csv")

# 1.1 统一 info 的节点列名并重命名关键列
info = info.rename(columns={
    'num': 'node_id',
    'count': 'capacity',
    'dynamic_pricing': 'time_pricing'
})
info['node_id'] = info['node_id'].astype(int)

# 1.2 创建时间映射表
time_raw['datetime'] = pd.to_datetime(time_raw[['year', 'month', 'day', 'hour', 'minute', 'second']])
time_raw['time_id'] = range(len(time_raw))
time_df = time_raw[['time_id', 'datetime']]
print("数据表读取完成。")


# 2. 修正：宽表→长表 (处理 时间行 x 站点列 的格式)
def reshape_data(df, value_name):
    """
    修正后的函数，用于正确处理 time-by-node 格式的宽表。
    """
    # 'timestamp' 列在此结构中类似索引，实际与 time_id 对应
    if 'timestamp' in df.columns:
        df = df.drop(columns=['timestamp'])

    df['time_id'] = df.index
    long_df = df.melt(id_vars='time_id', var_name='node_id', value_name=value_name)

    # 清理和类型转换
    long_df['node_id'] = long_df['node_id'].astype(int)
    long_df['time_id'] = long_df['time_id'].astype(int)
    return long_df


print("--- 2. 修正数据格式转换 (宽表 -> 长表) ---")
# 为了清晰，将'occupancy'重命名为'occupancy_count'
occ_long = reshape_data(occ, 'occupancy_count')
price_long = reshape_data(price, 'price')

# 3. 合并数据并计算真实占用率
print("--- 3. 合并数据并计算真实占用率 ---")
df = pd.merge(occ_long, price_long, on=['time_id', 'node_id'])
df = pd.merge(df, time_df, on='time_id')
df = pd.merge(df, info, on='node_id')

# ---!!! 核心修正：计算占用率 !!!---
# 将 capacity 为 0 的站点替换为 NaN，避免除以零错误
df['capacity'] = df['capacity'].replace(0, np.nan)
# 计算比率，如果 capacity 是 NaN 或 0，结果将是 NaN，我们再用 0 填充
df['occupancy_rate'] = (df['occupancy_count'] / df['capacity']).fillna(0)
# 将计算出的比率裁剪到 [0, 1] 区间，以防万一出现 >1 的异常数据
df['occupancy_rate'] = df['occupancy_rate'].clip(0, 1)
print("占用率计算完成。")

# 4. 基于 'occupancy_rate' 构造特征
print("--- 4. 基于真实占用率构造特征 ---")


def add_lag_stat(df, lag_steps=3, roll_steps=6):
    df = df.sort_values(['node_id', 'datetime'])
    # 使用 'occupancy_rate' 进行计算
    df['occ_rate_lag1'] = df.groupby('node_id')['occupancy_rate'].shift(lag_steps)
    df['occ_rate_rollmean'] = df.groupby('node_id')['occupancy_rate'].transform(
        lambda x: x.rolling(roll_steps, min_periods=1).mean()
    )
    return df


df = add_lag_stat(df)

# 时间特征
df['hour'] = df['datetime'].dt.hour
df['dow'] = df['datetime'].dt.dayofweek
df['minute'] = df['datetime'].dt.minute
print("特征构造完成。")

# --- 数据清洗 ---
df = df.replace([np.inf, -np.inf], np.nan)
# 核心目标列现在是 occupancy_rate
df = df.dropna(subset=['occupancy_rate'])
df['price'] = df['price'].clip(0, 10)
df = df.fillna(0)

# 5. 划分训练 / 验证 / 测试 (6:2:2 按时间切)
print("--- 5. 划分数据集 ---")
df = df.sort_values('datetime')
n = len(df)
train_df = df.iloc[:int(0.6 * n)]
val_df = df.iloc[int(0.6 * n):int(0.8 * n)]
test_df = df.iloc[int(0.8 * n):]

# 更新特征列
feat_cols = ['occ_rate_lag1', 'occ_rate_rollmean', 'price', 'capacity',
             'CBD', 'time_pricing', 'hour', 'dow', 'minute']


# 6. 训练 & 评估函数
def run_pred_len(pred_len_min=15):
    print(f"\n--- 6. 开始训练预测未来 {pred_len_min} 分钟的模型 ---")
    tmp = df.copy()
    shift_steps = max(1, pred_len_min // 5)  # 时间间隔是5分钟

    # --- 修正：目标变量 'y' 基于 'occupancy_rate' ---
    tmp['y'] = tmp.groupby('node_id')['occupancy_rate'].shift(-shift_steps)

    tmp = tmp.dropna(subset=['y'])
    tmp = tmp[tmp['y'].between(0, 1)]

    train = tmp[tmp['datetime'] <= train_df['datetime'].max()]
    test = tmp[tmp['datetime'] > val_df['datetime'].max()]

    rf = RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf.fit(train[feat_cols], train['y'])

    pred = rf.predict(test[feat_cols])
    pred = np.clip(pred, 0, 1)
    true = test['y'].values
    mape_val = mape(true, pred)
    rmse_val = np.sqrt(mse(true, pred))
    print(f"模型评估 (Pred_len={pred_len_min}min):  MAPE={mape_val:.2%}  RMSE={rmse_val:.3f}")
    return pred, true, test, rf


# 7. 主流程
print("--- 7. 执行不同预测时长的训练流程 ---")
results = {}
for min_val in [15, 30, 45, 60]:
    pred, true, test_df_split, model = run_pred_len(min_val)
    results[min_val] = (pred, true, test_df_split, model)

# 8. 可视化
print("\n--- 8. 可视化结果 ---")
# a. 单个节点预测曲线
node_viz = 102  # 选一个存在的节点ID
tmp_viz = results[15][2].copy()
tmp_viz['prediction'] = results[15][0]
node_sub = tmp_viz[tmp_viz['node_id'] == node_viz]

if not node_sub.empty:
    plt.figure(figsize=(12, 5))
    plt.plot(node_sub['datetime'], node_sub['y'], label='True Occupancy Rate', alpha=0.8)
    plt.plot(node_sub['datetime'], node_sub['prediction'], label='Predicted Rate (15 min)', linestyle='--')
    plt.title(f'Node {node_viz} Occupancy Rate Prediction')
    plt.ylabel("Occupancy Rate")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
else:
    print(f"节点 {node_viz} 在测试集中没有数据，无法绘制曲线。")

# b. 热力图
tmp_heatmap = results[15][2].copy()
tmp_heatmap['prediction'] = results[15][0]

if not tmp_heatmap.empty:
    target_hour = tmp_heatmap['datetime'].max().floor('H')
    hour_df = tmp_heatmap[tmp_heatmap['datetime'].dt.floor('H') == target_hour]

    if not hour_df.empty:
        heatmap_true = hour_df.pivot_table(values='y', index='node_id', columns='datetime')

        plt.figure(figsize=(12, 8))
        sns.heatmap(heatmap_true, cmap='RdYlBu_r', vmin=0, vmax=1, cbar_kws={'label': 'Occupancy Rate'})
        plt.title(f'True Occupancy Rate Heatmap\nHour: {target_hour.strftime("%Y-%m-%d %H:00")}')
        plt.xlabel('Time')
        plt.ylabel('Node ID')
        plt.tight_layout()
        plt.show()
    else:
        print("错误: 无法在测试集的最后时段找到有效数据来生成热力图。")
else:
    print("错误: 测试集为空，无法生成热力图。")

# 9. 保存模型
print("\n--- 9. 保存模型 ---")
joblib.dump(results[15][3], "rf_15min.pkl")
print("模型已保存为 rf_15min.pkl")