# 深圳充电桩时空需求预测项目

这是一个基于深圳充电桩历史数据的时空需求预测项目。项目使用 Python 和 Scikit-learn 的随机森林模型，对未来15/30/45/60分钟的充电桩占用率进行预测。

## 项目特点
- **数据清洗与预处理**: 对原始数据进行格式转换（宽表转长表）、特征工程和清洗。
- **特征工程**: 构建了滞后特征（Lag Features）、滑动窗口统计特征以及时间特征（小时、星期几等）。
- **模型训练**: 使用 `RandomForestRegressor` 作为核心模型进行训练和预测。
- **结果可视化**: 生成了单个充电站的预测曲线对比图和全局的热力图，直观展示模型效果和数据模式。

## 如何运行
1.  确保已安装 Python 3.x。
2.  克隆本仓库到本地。
3.  安装所需依赖库：
    ```bash
    pip install pandas numpy scikit-learn matplotlib seaborn joblib tqdm
    ```
4.  修改 `shenzhen_occupancy_predict.py` 脚本中的 `DATA_DIR` 路径为您本地的 `datasets` 文件夹路径。
5.  运行脚本：
    ```bash
    python shenzhen_occupancy_predict.py
    ```

## 结果展示

### 单节点（Node 102）占用率预测
下图展示了模型对 Node 102 未来15分钟占用率的预测值（橙色虚线）与真实值（蓝色实线）的对比。可以看出模型能很好地拟合真实数据的趋势。

![Node 102 Prediction](result_line_chart.png)

### 真实占用率热力图
下图展示了在某一小时内，不同充电站的占用率情况。颜色越偏向红色，代表占用率越高。

![Occupancy Heatmap](result_heatmap.png)